// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host tests for the SolutionIterator family: the all-solutions iterator (index ranges,
// granularity run criteria, grouped problems), the best-solution iterator, the top-solution
// iterator, and the Formocast-ranked (prediction-threshold <= 1) paths of both.

#include <gtest/gtest.h>

#include "ResultReporter.hpp"
#include "SolutionIterator.hpp"

#include <Tensile/AMDGPU.hpp>
#include <Tensile/ContractionLibrary.hpp>
#include <Tensile/ContractionProblemPredicates.hpp>
#include <Tensile/hip/HipHardware.hpp>
#include <Tensile/hip/HipUtils.hpp>

#include <hip/hip_runtime.h>

#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace TensileLite;
using namespace TensileLite::Client;

namespace
{
    // Returns fixed answers to the library queries the iterators make.
    class FixedLibrary : public ContractionLibrary
    {
    public:
        SolutionVector<ContractionSolution> top;
        std::shared_ptr<ContractionSolution> best;
        mutable int                          bestCalls = 0;
        mutable int                          topCalls  = 0;

        SolutionVector<ContractionSolution> findTopSolutions(ContractionProblemGemm const&,
                                                             Hardware const&,
                                                             int) const override
        {
            topCalls++;
            return top;
        }
        SolutionVector<ContractionSolution>
            findTopSolutionsGroupedGemm(std::vector<ContractionProblemGemm> const&,
                                        Hardware const&,
                                        int) const override
        {
            topCalls++;
            return top;
        }
        std::shared_ptr<ContractionSolution>
            getSolutionByIndex(ContractionProblemGemm const&, Hardware const&, int) const override
        {
            return nullptr;
        }
        std::shared_ptr<ContractionSolution> findBestSolution(ContractionProblemGemm const&,
                                                              Hardware const&,
                                                              double*) const override
        {
            bestCalls++;
            return best;
        }
        SolutionSet<ContractionSolution> findAllSolutions(ContractionProblemGemm const&,
                                                          Hardware const&,
                                                          SolutionLibrarySearchType) const override
        {
            return {};
        }
        SolutionSet<ContractionSolution>
            findAllSolutionsGroupedGemm(std::vector<ContractionProblemGemm> const&,
                                        Hardware const&,
                                        SolutionLibrarySearchType) const override
        {
            return {};
        }
        std::string type() const override
        {
            return "FixedLibrary";
        }
        std::string description() const override
        {
            return "FixedLibrary";
        }
    };

    class IteratorReporter : public ResultReporter
    {
    public:
        std::map<std::string, std::string> strings;
        std::map<std::string, int64_t>     ints;
        std::vector<std::string>           validations;
        std::string                        logged;

        void reportValue_string(std::string const& key, std::string const& value) override
        {
            strings[key] = value;
            if(key == ResultKey::Validation)
                validations.push_back(value);
        }
        void reportValue_uint(std::string const& key, uint64_t value) override
        {
            ints[key] = static_cast<int64_t>(value);
        }
        void reportValue_int(std::string const& key, int64_t value) override
        {
            ints[key] = value;
        }
        void reportValue_double(std::string const&, double) override {}
        void reportValue_sizes(std::string const&, std::vector<size_t> const&) override {}
        void reportValue_vecOfSizes(std::string const&,
                                    std::vector<std::vector<size_t>> const&) override
        {
        }
        void finalizeReport() override {}
        bool logAtLevel(LogLevel) override
        {
            return true;
        }
        void logMessage(LogLevel, std::string const& message) override
        {
            logged += message;
        }
    };

    // A problem type that is neither a GEMM nor a grouped GEMM.
    class OtherKindProblem : public ContractionProblem
    {
    public:
        OtherKindProblem()
            : ContractionProblem(0)
        {
        }
        std::vector<ConstantDescriptor> const constants() const override
        {
            return {};
        }
        std::string description() const override
        {
            return "OtherKind";
        }
    };

    std::shared_ptr<ContractionSolution> makeSolution(int index, unsigned macroTile)
    {
        auto s                             = std::make_shared<ContractionSolution>();
        s->index                           = index;
        s->libraryLogicIndex               = 100 + index;
        s->sizeMapping.macroTile           = TensileLite::dim3(macroTile, macroTile, 1);
        s->sizeMapping.threadTile          = TensileLite::dim3(4, 4, 1);
        s->sizeMapping.workGroupSize       = TensileLite::dim3(256, 1, 1);
        s->sizeMapping.depthU              = 32;
        s->sizeMapping.matrixInstruction   = {16, 16, 16, 1};
        s->sizeMapping.waveNum             = 4;
        s->sizeMapping.waveGroup           = {2, 2};
        s->sizeMapping.globalSplitU        = 1;
        s->sizeMapping.CUOccupancy         = 1;
        s->sizeMapping.NumLoadsCoalescedA  = 1;
        s->sizeMapping.NumLoadsCoalescedB  = 1;
        s->sizeMapping.WavefrontSize       = 64;
        s->sizeMapping.workGroupMapping    = 1;
        s->sizeMapping.globalAccumulation  = 0;
        return s;
    }

    po::variables_map iteratorArgs(bool best, double threshold, int start, int count, double gran)
    {
        po::variables_map vm;
        vm["best-solution"].value()             = best;
        vm["PrintWinnersOnly"].value()          = false;
        vm["prediction-threshold"].value()      = threshold;
        vm["print-rejected-predicates"].value() = false;
        vm["require-selected-solution"].value() = false;
        vm["solution-start-idx"].value()        = start;
        vm["num-solutions"].value()             = count;
        vm["granularity-threshold"].value()     = gran;
        return vm;
    }

    struct SolutionIteratorModesTest : public ::testing::Test
    {
        std::shared_ptr<FixedLibrary> selector = std::make_shared<FixedLibrary>();
        std::shared_ptr<MasterContractionLibrary> library
            = std::make_shared<MasterContractionLibrary>();
        std::shared_ptr<Hardware> hardware
            = std::make_shared<AMDGPU>(AMDGPU::Processor::gfx950, 256, "MI350");
        std::shared_ptr<IteratorReporter> reporter = std::make_shared<IteratorReporter>();

        std::vector<std::shared_ptr<ContractionSolution>> sols;

        ContractionProblemGemm problem
            = ContractionProblemGemm::GEMM(false, false, 64, 64, 64, 64, 64, 64, 0.0, false, 1);

        void SetUp() override
        {
            problem.setComputeInputTypeA(rocisa::DataType::Float);
            problem.setComputeInputTypeB(rocisa::DataType::Float);
            problem.setAlphaType(rocisa::DataType::Float);
            problem.setBetaType(rocisa::DataType::Float);
            // Indices 0, 1, 2 and 4 (3 is missing).
            for(int i : {0, 1, 2, 4})
            {
                auto s = makeSolution(i, i == 2 ? 48 : 16);
                sols.push_back(s);
                library->solutions[i] = s;
            }
            library->library = selector;
        }

        // Runs the iterator over the problem and returns the indices of the solutions that
        // it visits and of those runCurrentSolution accepts.
        std::pair<std::vector<int>, std::vector<int>> drain(SolutionIterator& it,
                                                            ContractionProblem* p)
        {
            std::vector<int> visited, accepted;
            it.preProblem(p);
            int guard = 0;
            while(it.moreSolutionsInProblem() && guard++ < 32)
            {
                auto solution = it.getSolution();
                if(solution)
                {
                    visited.push_back(solution->index);
                    it.preSolution(solution.get());
                    if(it.runCurrentSolution())
                        accepted.push_back(solution->index);
                }
                else
                {
                    visited.push_back(-1);
                }
                it.postSolution();
            }
            it.postProblem();
            return {visited, accepted};
        }
    };
}

TEST_F(SolutionIteratorModesTest, EmptyLibraryIsRejected)
{
    auto empty     = std::make_shared<MasterContractionLibrary>();
    empty->library = selector;
    EXPECT_THROW(AllSolutionsIterator(empty, hardware, 2.0, -1, -1, false, false),
                 std::runtime_error);
}

TEST_F(SolutionIteratorModesTest, GranularityCriterionFiltersSolutions)
{
    double g16 = sols[0]->projectedPerformance(problem, *hardware).granularities.totalGranularity;
    double g48 = sols[2]->projectedPerformance(problem, *hardware).granularities.totalGranularity;
    ASSERT_GT(g16, g48);
    double threshold = (g16 + g48) / 2.0;

    auto noCriteria = AllSolutionsIterator::CreateCriteria(
        library, hardware, iteratorArgs(false, 2.0, -1, -1, 0.0));
    EXPECT_TRUE(noCriteria.empty());

    auto args     = iteratorArgs(false, 2.0, -1, -1, threshold);
    auto criteria = AllSolutionsIterator::CreateCriteria(library, hardware, args);
    ASSERT_EQ(criteria.size(), 1u);
    EXPECT_TRUE(criteria[0](problem, *hardware, *sols[0]));
    EXPECT_FALSE(criteria[0](problem, *hardware, *sols[2]));

    auto it = SolutionIterator::Default(library, hardware, args);
    it->setReporter(reporter);
    auto [visited, accepted] = drain(*it, &problem);
    EXPECT_EQ(accepted, (std::vector<int>{0, 1, 4}));
}

TEST_F(SolutionIteratorModesTest, GroupedProblemChecksEveryGemm)
{
    ContractionProblemGroupedGemm grouped;
    grouped.gemms = {problem, problem};

    auto args = iteratorArgs(false, 2.0, 0, 2, 1e-9);
    auto it   = SolutionIterator::Default(library, hardware, args);
    it->setReporter(reporter);
    auto [visited, accepted] = drain(*it, &grouped);
    EXPECT_EQ(visited, (std::vector<int>{0, 1}));
    EXPECT_EQ(accepted, visited);
    EXPECT_EQ(grouped.gemms[0].groupedGemmCount(), 2);

    // One gemm that violates the problem predicate rejects the solution for the group.
    sols[1]->problemPredicate = std::make_shared<Predicates::Contraction::SizeMultiple>(0, 128);
    auto rejected             = drain(*it, &grouped);
    EXPECT_EQ(rejected.second, (std::vector<int>{0}));
    EXPECT_EQ(reporter->validations.back(), "DID_NOT_SATISFY_ASSERTS");

    // A run criterion no solution meets rejects every solution for the group.
    auto strict = SolutionIterator::Default(library, hardware, iteratorArgs(false, 2.0, 0, 2, 1e9));
    strict->setReporter(reporter);
    EXPECT_TRUE(drain(*strict, &grouped).second.empty());
}

TEST_F(SolutionIteratorModesTest, UnknownProblemKindIsRejected)
{
    OtherKindProblem other;

    AllSolutionsIterator all(library,
                             hardware,
                             2.0,
                             0,
                             1,
                             false,
                             false,
                             AllSolutionsIterator::CreateCriteria(
                                 library, hardware, iteratorArgs(false, 2.0, 0, 1, 1e-9)));
    all.setReporter(reporter);
    all.preProblem(&other);
    EXPECT_THROW(all.runCurrentSolution(), std::runtime_error);

    BestSolutionIterator best(library, hardware, false, false);
    EXPECT_THROW(best.preProblem(&other), std::runtime_error);

    TopSolutionIterator top(library, hardware, 2.0, 1, false, false, false);
    EXPECT_THROW(top.preProblem(&other), std::runtime_error);
}

TEST_F(SolutionIteratorModesTest, BestSolutionIteratorRunsOneSolution)
{
    BestSolutionIterator it(library, hardware, false, false);
    it.setReporter(reporter);

    selector->best           = sols[2];
    auto [visited, accepted] = drain(it, &problem);
    EXPECT_EQ(visited, (std::vector<int>{2}));
    EXPECT_EQ(accepted, visited);
    EXPECT_EQ(reporter->ints.at(ResultKey::SolutionIndex), 0);
    EXPECT_EQ(reporter->ints.at(ResultKey::SolutionLibraryIndex), 102);
    EXPECT_EQ(reporter->strings.at(ResultKey::SolutionProgress), "1/1");

    // Without a selection it falls back to library solution 0.
    selector->best = nullptr;
    EXPECT_EQ(drain(it, &problem).first, (std::vector<int>{0}));

    // Grouped problems ask about the first gemm.
    ContractionProblemGroupedGemm grouped;
    grouped.gemms  = {problem};
    selector->best = sols[1];
    int calls      = selector->bestCalls;
    EXPECT_EQ(drain(it, &grouped).first, (std::vector<int>{1}));
    EXPECT_EQ(selector->bestCalls, calls + 1);
}

TEST_F(SolutionIteratorModesTest, TopSolutionIteratorGroupedAndThresholdModes)
{
    ContractionProblemGroupedGemm grouped;
    grouped.gemms = {problem, problem};
    selector->top = {sols[1]};

    TopSolutionIterator groupedIt(library, hardware, 2.0, 1, false, false, false);
    groupedIt.setReporter(reporter);
    EXPECT_EQ(drain(groupedIt, &grouped).first, (std::vector<int>{1}));

    // prediction-threshold <= 1 on hardware without an analytical model: the library is
    // still asked for its top solutions unless numSolutions is -1, and the queue that
    // drives iteration stays empty, so nothing runs.
    TopSolutionIterator ranked(library, hardware, 0.5, 2, false, false, false);
    ranked.setReporter(reporter);
    int calls = selector->topCalls;
    ranked.preProblem(&problem);
    EXPECT_EQ(selector->topCalls, calls + 1);
    EXPECT_FALSE(ranked.moreSolutionsInProblem());
    EXPECT_EQ(ranked.getSolution(), sols[1]);
    // The Formocast progress string is reported even without a prediction.
    ranked.preSolution(sols[1].get());
    auto progress = reporter->strings.at(ResultKey::SolutionProgress);
    EXPECT_NE(progress.find("MT0: "), std::string::npos) << progress;
    EXPECT_NE(progress.find("hitrate,"), std::string::npos) << progress;

    TopSolutionIterator unlimited(library, hardware, 0.5, -1, false, false, false);
    unlimited.setReporter(reporter);
    calls = selector->topCalls;
    unlimited.preProblem(&problem);
    EXPECT_EQ(selector->topCalls, calls);
    // Nothing selected: falls back to library solution 0.
    EXPECT_EQ(unlimited.getSolution(), sols[0]);
}

TEST_F(SolutionIteratorModesTest, TopSolutionRequireSelectedSolutionGrouped)
{
    ContractionProblemGroupedGemm grouped;
    grouped.gemms = {problem};
    TopSolutionIterator it(library, hardware, 2.0, 1, true, false, false);
    it.setReporter(reporter);
    it.preProblem(&grouped);
    EXPECT_FALSE(it.moreSolutionsInProblem());
    EXPECT_EQ(it.error(), 1);
    EXPECT_NE(reporter->logged.find("No solution selected"), std::string::npos);
}

// The Formocast-ranked paths need hardware with an analytical model: a real device.
namespace
{
    std::shared_ptr<Hardware> analyticalDevice()
    {
        int count = 0;
        if(hipGetDeviceCount(&count) != hipSuccess || count < 1)
            return nullptr;
        auto hw  = hip::GetCurrentDevice();
        auto hip = std::dynamic_pointer_cast<hip::HipAMDGPU>(hw);
        if(!hip || !hip->analyticalHardware)
            return nullptr;
        return hw;
    }

    // Captures what f prints to stdout, restoring stdout if f throws.
    template <typename F>
    std::string captureStdout(F&& f)
    {
        ::testing::internal::CaptureStdout();
        try
        {
            f();
        }
        catch(...)
        {
            std::cout << ::testing::internal::GetCapturedStdout();
            throw;
        }
        return ::testing::internal::GetCapturedStdout();
    }
}

TEST_F(SolutionIteratorModesTest, AllSolutionsFormocastRanking)
{
    auto device = analyticalDevice();
    if(!device)
        GTEST_SKIP() << "needs a device with an analytical hardware model";

    // Threshold 1.0 keeps every predicted solution; they run in predicted order.
    {
        AllSolutionsIterator it(library, device, 1.0, -1, -1, false, false);
        it.setReporter(reporter);
        std::pair<std::vector<int>, std::vector<int>> result;
        auto out = captureStdout([&] { result = drain(it, &problem); });
        auto& visited = result.first;
        EXPECT_NE(out.find("predict performance is "), std::string::npos);
        EXPECT_EQ(std::set<int>(visited.begin(), visited.end()), (std::set<int>{0, 1, 2, 4}));
        EXPECT_EQ(visited.size(), 4u);
        EXPECT_NE(reporter->strings.at(ResultKey::SolutionProgress).find("MT0: "),
                  std::string::npos);
    }
    // Threshold 0 keeps only the best prediction.
    {
        AllSolutionsIterator it(library, device, 0.0, -1, -1, false, false);
        it.setReporter(reporter);
        std::pair<std::vector<int>, std::vector<int>> result;
        captureStdout([&] { result = drain(it, &problem); });
        auto& visited = result.first;
        EXPECT_EQ(visited.size(), 1u);
    }
    // Threshold 0.5 keeps the solutions predicted at least as fast as the median.
    {
        AllSolutionsIterator it(library, device, 0.5, -1, -1, false, false);
        it.setReporter(reporter);
        std::pair<std::vector<int>, std::vector<int>> result;
        captureStdout([&] { result = drain(it, &problem); });
        EXPECT_GE(result.first.size(), 1u);
        EXPECT_LE(result.first.size(), 4u);
    }
    // Solutions that fail their predicates are left out of the ranking.
    {
        sols[1]->problemPredicate
            = std::make_shared<Predicates::Contraction::SizeMultiple>(0, 128);
        AllSolutionsIterator it(library, device, 1.0, -1, -1, false, false);
        it.setReporter(reporter);
        std::pair<std::vector<int>, std::vector<int>> result;
        captureStdout([&] { result = drain(it, &problem); });
        auto& visited = result.first;
        EXPECT_EQ(std::set<int>(visited.begin(), visited.end()), (std::set<int>{0, 2, 4}));
    }
    // When every solution is rejected nothing is ranked and nothing runs.
    {
        for(auto& sol : sols)
            sol->hardwarePredicate = std::make_shared<Predicates::False<Hardware>>();
        AllSolutionsIterator it(library, device, 1.0, -1, -1, false, false);
        it.setReporter(reporter);
        std::pair<std::vector<int>, std::vector<int>> result;
        auto out = captureStdout([&] { result = drain(it, &problem); });
        EXPECT_TRUE(result.first.empty());
        EXPECT_NE(out.find("no solution supports this problem"), std::string::npos) << out;
    }
}

TEST_F(SolutionIteratorModesTest, TopSolutionFormocastRanking)
{
    auto device = analyticalDevice();
    if(!device)
        GTEST_SKIP() << "needs a device with an analytical hardware model";

    selector->top = {sols[0], sols[1], sols[2]};
    TopSolutionIterator it(library, device, 1.0, 3, false, false, false);
    it.setReporter(reporter);
    auto [visited, accepted] = drain(it, &problem);
    // The ranked top iterator runs the single best predicted solution.
    ASSERT_EQ(visited.size(), 1u);
    EXPECT_TRUE(visited[0] == 0 || visited[0] == 1 || visited[0] == 2);
    EXPECT_NE(reporter->strings.at(ResultKey::SolutionProgress).find("MT0: "),
              std::string::npos);

    // A rejected solution is not ranked.
    sols[0]->hardwarePredicate = std::make_shared<Predicates::False<Hardware>>();
    sols[1]->hardwarePredicate = std::make_shared<Predicates::False<Hardware>>();
    TopSolutionIterator it2(library, device, 1.0, 3, false, false, false);
    it2.setReporter(reporter);
    EXPECT_EQ(drain(it2, &problem).first, (std::vector<int>{2}));

    // When every candidate is rejected nothing is ranked and nothing runs.
    sols[2]->hardwarePredicate = std::make_shared<Predicates::False<Hardware>>();
    TopSolutionIterator it3(library, device, 1.0, 3, false, false, false);
    it3.setReporter(reporter);
    EXPECT_TRUE(drain(it3, &problem).first.empty());
}
