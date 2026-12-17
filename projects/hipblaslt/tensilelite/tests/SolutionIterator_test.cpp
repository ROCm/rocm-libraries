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

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using namespace TensileLite;
using namespace TensileLite::Client;

namespace
{
    // Returns fixed answers to the library queries the iterators make, and records the
    // sizes of the problems findBestSolution was asked about.
    class FixedLibrary : public ContractionLibrary
    {
    public:
        SolutionVector<ContractionSolution> top;
        std::shared_ptr<ContractionSolution> best;
        mutable int                          bestCalls = 0;
        mutable int                          topCalls  = 0;
        mutable std::vector<std::vector<size_t>> bestProblemSizes;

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
        std::shared_ptr<ContractionSolution> findBestSolution(ContractionProblemGemm const& asked,
                                                              Hardware const&,
                                                              double*) const override
        {
            bestCalls++;
            bestProblemSizes.push_back(asked.problemSizes());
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
        // Every solution-progress value reported, in order.
        std::vector<std::string> progress;
        std::string              logged;

        void reportValue_string(std::string const& key, std::string const& value) override
        {
            strings[key] = value;
            if(key == ResultKey::Validation)
                validations.push_back(value);
            if(key == ResultKey::SolutionProgress)
                progress.push_back(value);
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

    // A float GEMM with M = m and N = K = 64.
    ContractionProblemGemm floatGemm(size_t m)
    {
        auto gemm = ContractionProblemGemm::GEMM(false, false, m, 64, 64, m, 64, m, 0.0, false, 1);
        gemm.setComputeInputTypeA(rocisa::DataType::Float);
        gemm.setComputeInputTypeB(rocisa::DataType::Float);
        gemm.setAlphaType(rocisa::DataType::Float);
        gemm.setBetaType(rocisa::DataType::Float);
        return gemm;
    }

    // Hardware with an analytical model, built on the host: the Formocast-ranked paths
    // need the model, not a device.
    std::shared_ptr<Hardware> analyticalHardware()
    {
        auto hw                = std::make_shared<hip::HipAMDGPU>();
        hw->processor          = AMDGPU::Processor::gfx950;
        hw->computeUnitCount   = 256;
        hw->deviceName         = "MI350";
        hw->analyticalHardware = std::make_shared<origami::hardware_t>(
            origami::hardware_t::architecture_t::gfx950,
            256,
            163840,
            262144,
            8,
            1.0,
            1.0,
            1.0,
            4000000,
            1.2,
            1,
            std::make_tuple(0.0, 0.008, 0.0));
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

    // v without the entries equal to value.
    std::vector<int> without(std::vector<int> v, int value)
    {
        v.erase(std::remove(v.begin(), v.end(), value), v.end());
        return v;
    }

    struct SolutionIteratorModesTest : public ::testing::Test
    {
        std::shared_ptr<FixedLibrary> selector = std::make_shared<FixedLibrary>();
        std::shared_ptr<MasterContractionLibrary> library
            = std::make_shared<MasterContractionLibrary>();
        // No analytical model: a plain AMDGPU is not a HipAMDGPU.
        std::shared_ptr<Hardware> hardware
            = std::make_shared<AMDGPU>(AMDGPU::Processor::gfx950, 256, "MI350");
        std::shared_ptr<IteratorReporter> reporter = std::make_shared<IteratorReporter>();

        std::vector<std::shared_ptr<ContractionSolution>> sols;

        ContractionProblemGemm problem = floatGemm(64);

        void SetUp() override
        {
            // Indices 0, 1, 2 and 4 (3 is missing). 0, 1 and 4 have the same size mapping.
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

        // What a Formocast-ranked iterator did for one problem.
        struct RankedRun
        {
            std::vector<int> visited;
            // The predicted time of each visited solution, as reported in its progress string
            // ("...,<idx>-><prediction> us, ...").
            std::vector<double> predictions;
            std::string         out;
        };

        RankedRun drainRanked(SolutionIterator& it, ContractionProblem* p)
        {
            RankedRun run;
            reporter->progress.clear();
            run.out = captureStdout([&] { run.visited = drain(it, p).first; });
            for(auto const& progress : reporter->progress)
            {
                auto arrow = progress.rfind("->");
                if(arrow == std::string::npos)
                {
                    ADD_FAILURE() << "no prediction in progress string: " << progress;
                    continue;
                }
                try
                {
                    run.predictions.push_back(std::stod(progress.substr(arrow + 2)));
                }
                catch(std::exception const&)
                {
                    ADD_FAILURE() << "unreadable prediction in progress string: " << progress;
                }
            }
            return run;
        }

        void setHardwarePredicates(std::vector<int> const& positions, bool value)
        {
            for(int i : positions)
            {
                if(value)
                    sols[i]->hardwarePredicate = std::make_shared<Predicates::True<Hardware>>();
                else
                    sols[i]->hardwarePredicate = std::make_shared<Predicates::False<Hardware>>();
            }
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
    ASSERT_GT(g48, 0.0);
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
    // Every index from the first to the last is visited; index 3 has no solution.
    EXPECT_EQ(visited, (std::vector<int>{0, 1, 2, -1, 4}));
    EXPECT_EQ(accepted, (std::vector<int>{0, 1, 4}));

    // A granularity equal to the threshold meets it; anything below does not.
    auto atG16 = AllSolutionsIterator::CreateCriteria(
        library, hardware, iteratorArgs(false, 2.0, -1, -1, g16));
    ASSERT_EQ(atG16.size(), 1u);
    EXPECT_TRUE(atG16[0](problem, *hardware, *sols[0]));
    EXPECT_FALSE(atG16[0](problem, *hardware, *sols[2]));

    auto atG48 = AllSolutionsIterator::CreateCriteria(
        library, hardware, iteratorArgs(false, 2.0, -1, -1, g48));
    ASSERT_EQ(atG48.size(), 1u);
    EXPECT_TRUE(atG48[0](problem, *hardware, *sols[0]));
    EXPECT_TRUE(atG48[0](problem, *hardware, *sols[2]));

    auto aboveG16 = AllSolutionsIterator::CreateCriteria(
        library,
        hardware,
        iteratorArgs(
            false, 2.0, -1, -1, std::nextafter(g16, std::numeric_limits<double>::infinity())));
    ASSERT_EQ(aboveG16.size(), 1u);
    EXPECT_FALSE(aboveG16[0](problem, *hardware, *sols[0]));
}

TEST_F(SolutionIteratorModesTest, GroupedProblemChecksEveryGemm)
{
    // Two different gemms: M = 64 and M = 96.
    ContractionProblemGroupedGemm grouped;
    grouped.gemms = {problem, floatGemm(96)};

    auto args = iteratorArgs(false, 2.0, 0, 2, 1e-9);
    auto it   = SolutionIterator::Default(library, hardware, args);
    it->setReporter(reporter);
    auto [visited, accepted] = drain(*it, &grouped);
    EXPECT_EQ(visited, (std::vector<int>{0, 1}));
    EXPECT_EQ(accepted, visited);
    EXPECT_EQ(grouped.gemms[0].groupedGemmCount(), 2);
    EXPECT_EQ(grouped.gemms[1].groupedGemmCount(), 2);

    // A solution that is valid for the first gemm but not for the second is rejected for
    // the group.
    sols[1]->problemPredicate = std::make_shared<Predicates::Contraction::SizeMultiple>(0, 64);
    ASSERT_TRUE((*sols[1]->problemPredicate)(grouped.gemms[0]));
    ASSERT_FALSE((*sols[1]->problemPredicate)(grouped.gemms[1]));
    size_t validationsBefore = reporter->validations.size();
    auto   rejected          = drain(*it, &grouped);
    EXPECT_EQ(rejected.first, (std::vector<int>{0, 1}));
    EXPECT_EQ(rejected.second, (std::vector<int>{0}));
    ASSERT_EQ(reporter->validations.size(), validationsBefore + 1);
    EXPECT_EQ(reporter->validations.back(), "DID_NOT_SATISFY_ASSERTS");

    // The same solution runs for a group whose gemms all satisfy it.
    ContractionProblemGroupedGemm uniform;
    uniform.gemms = {problem, problem};
    EXPECT_EQ(drain(*it, &uniform).second, (std::vector<int>{0, 1}));

    // A run criterion no solution meets rejects every solution for the group.
    auto strict = SolutionIterator::Default(library, hardware, iteratorArgs(false, 2.0, 0, 2, 1e9));
    strict->setReporter(reporter);
    auto none = drain(*strict, &uniform);
    EXPECT_EQ(none.first, (std::vector<int>{0, 1}));
    EXPECT_TRUE(none.second.empty());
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
    ASSERT_EQ(reporter->ints.count(ResultKey::SolutionIndex), 1u);
    EXPECT_EQ(reporter->ints[ResultKey::SolutionIndex], 0);
    ASSERT_EQ(reporter->ints.count(ResultKey::SolutionLibraryIndex), 1u);
    EXPECT_EQ(reporter->ints[ResultKey::SolutionLibraryIndex], 102);
    ASSERT_EQ(reporter->strings.count(ResultKey::SolutionProgress), 1u);
    EXPECT_EQ(reporter->strings[ResultKey::SolutionProgress], "1/1");
    ASSERT_EQ(selector->bestProblemSizes.size(), 1u);
    EXPECT_EQ(selector->bestProblemSizes.back(), problem.problemSizes());

    // Without a selection it falls back to library solution 0.
    selector->best = nullptr;
    EXPECT_EQ(drain(it, &problem).first, (std::vector<int>{0}));

    // Grouped problems ask about the first gemm.
    ContractionProblemGroupedGemm grouped;
    grouped.gemms = {floatGemm(96), problem};
    ASSERT_NE(grouped.gemms[0].problemSizes(), grouped.gemms[1].problemSizes());
    selector->best = sols[1];
    int calls      = selector->bestCalls;
    EXPECT_EQ(drain(it, &grouped).first, (std::vector<int>{1}));
    EXPECT_EQ(selector->bestCalls, calls + 1);
    ASSERT_FALSE(selector->bestProblemSizes.empty());
    EXPECT_EQ(selector->bestProblemSizes.back(), grouped.gemms[0].problemSizes());
}

// prediction-threshold <= 1 on hardware without an analytical model: there is nothing to
// rank by, so every solution in the index range runs in index order.
TEST_F(SolutionIteratorModesTest, AllSolutionsWithoutAnalyticalModelRunsInIndexOrder)
{
    AllSolutionsIterator it(library, hardware, 0.5, -1, -1, false, false);
    it.setReporter(reporter);
    auto [visited, accepted] = drain(it, &problem);
    EXPECT_EQ(visited, (std::vector<int>{0, 1, 2, -1, 4}));
    EXPECT_EQ(accepted, (std::vector<int>{0, 1, 2, 4}));
    // The progress is the plain "index/last index", not a prediction.
    ASSERT_EQ(reporter->progress.size(), 4u);
    EXPECT_EQ(reporter->progress,
              (std::vector<std::string>{"0/4", "1/4", "2/4", "4/4"}));

    // A solution that fails its predicates is still visited, but does not run.
    sols[1]->problemPredicate = std::make_shared<Predicates::Contraction::SizeMultiple>(0, 128);
    auto second               = drain(it, &problem);
    EXPECT_EQ(second.first, (std::vector<int>{0, 1, 2, -1, 4}));
    EXPECT_EQ(second.second, (std::vector<int>{0, 2, 4}));

    // Threshold 0 as well.
    AllSolutionsIterator zero(library, hardware, 0.0, 0, 2, false, false);
    zero.setReporter(reporter);
    EXPECT_EQ(drain(zero, &problem).first, (std::vector<int>{0, 1}));
}

TEST_F(SolutionIteratorModesTest, TopSolutionIteratorGroupedAndThresholdModes)
{
    ContractionProblemGroupedGemm grouped;
    grouped.gemms = {problem, problem};
    selector->top = {sols[1]};

    TopSolutionIterator groupedIt(library, hardware, 2.0, 1, false, false, false);
    groupedIt.setReporter(reporter);
    EXPECT_EQ(drain(groupedIt, &grouped).first, (std::vector<int>{1}));

    // prediction-threshold <= 1 on hardware without an analytical model: there is nothing
    // to rank by, so the solutions the library selected run in the order it returned them.
    selector->top = {sols[2], sols[1]};
    TopSolutionIterator unranked(library, hardware, 0.5, 2, false, false, false);
    unranked.setReporter(reporter);
    int calls = selector->topCalls;
    reporter->progress.clear();
    auto [visited, accepted] = drain(unranked, &problem);
    EXPECT_EQ(selector->topCalls, calls + 1);
    EXPECT_EQ(visited, (std::vector<int>{2, 1}));
    EXPECT_EQ(accepted, visited);
    EXPECT_FALSE(unranked.moreSolutionsInProblem());
    // The progress is the plain "position/count", not a prediction.
    EXPECT_EQ(reporter->progress, (std::vector<std::string>{"0/2", "1/2"}));
    ASSERT_EQ(reporter->ints.count(ResultKey::SolutionIndex), 1u);
    EXPECT_EQ(reporter->ints[ResultKey::SolutionIndex], 1);
    ASSERT_EQ(reporter->ints.count(ResultKey::SolutionLibraryIndex), 1u);
    EXPECT_EQ(reporter->ints[ResultKey::SolutionLibraryIndex], 101);

    // A second problem on the same iterator runs the same way.
    EXPECT_EQ(drain(unranked, &problem).first, (std::vector<int>{2, 1}));

    // Current behaviour, not a statement of intent: with prediction-threshold <= 1 and
    // numSolutions == -1 the library is not asked for its top solutions at all, so on the
    // first problem nothing is selected and the iterator falls back to library solution 0.
    TopSolutionIterator unlimited(library, hardware, 0.5, -1, false, false, false);
    unlimited.setReporter(reporter);
    calls = selector->topCalls;
    unlimited.preProblem(&problem);
    EXPECT_EQ(selector->topCalls, calls);
    ASSERT_TRUE(unlimited.moreSolutionsInProblem());
    EXPECT_EQ(unlimited.getSolution(), sols[0]);
}

// The Formocast-ranked paths. Solutions 0, 1 and 4 have the same size mapping, so they get
// the same prediction and, the sort being stable, keep their index order; solution 2 lands
// before or after them.
TEST_F(SolutionIteratorModesTest, AllSolutionsFormocastRanking)
{
    auto device = analyticalHardware();

    // Threshold 1.0 keeps every predicted solution; they run in predicted order.
    AllSolutionsIterator it(library, device, 1.0, -1, -1, false, false);
    it.setReporter(reporter);
    auto full = drainRanked(it, &problem);
    EXPECT_NE(full.out.find("predict performance is "), std::string::npos) << full.out;
    ASSERT_EQ(full.visited.size(), 4u);
    EXPECT_EQ(std::set<int>(full.visited.begin(), full.visited.end()),
              (std::set<int>{0, 1, 2, 4}));
    ASSERT_EQ(full.predictions.size(), 4u);
    EXPECT_TRUE(std::is_sorted(full.predictions.begin(), full.predictions.end()));
    EXPECT_EQ(without(full.visited, 2), (std::vector<int>{0, 1, 4}));
    {
        std::map<int, double> predictionOf;
        for(size_t i = 0; i < full.visited.size(); i++)
            predictionOf[full.visited[i]] = full.predictions[i];
        EXPECT_EQ(predictionOf[0], predictionOf[1]);
        EXPECT_EQ(predictionOf[0], predictionOf[4]);
    }
    ASSERT_FALSE(reporter->progress.empty());
    EXPECT_NE(reporter->progress.back().find("MT0: "), std::string::npos);
    // The best prediction is the one announced.
    EXPECT_NE(full.out.find(", idx = " + std::to_string(full.visited[0]) + "\n"),
              std::string::npos)
        << full.out;

    // Threshold 0 keeps only the best prediction.
    {
        AllSolutionsIterator best(library, device, 0.0, -1, -1, false, false);
        best.setReporter(reporter);
        auto run = drainRanked(best, &problem);
        EXPECT_EQ(run.visited, (std::vector<int>{full.visited[0]}));
        EXPECT_TRUE(full.visited[0] == 0 || full.visited[0] == 2);
    }
    // Threshold 0.5 with four candidates keeps those predicted no slower than the third:
    // the first three, and the fourth as well when it ties with the third.
    {
        AllSolutionsIterator half(library, device, 0.5, -1, -1, false, false);
        half.setReporter(reporter);
        auto run = drainRanked(half, &problem);
        // The threshold is the prediction at index size * 0.5 = 2 of the full ranking.
        size_t kept = 0;
        for(double prediction : full.predictions)
            if(prediction <= full.predictions[2])
                kept++;
        ASSERT_EQ(run.visited.size(), kept);
        EXPECT_EQ(run.visited,
                  std::vector<int>(full.visited.begin(),
                                   full.visited.begin() + run.visited.size()));
        EXPECT_TRUE(std::is_sorted(run.predictions.begin(), run.predictions.end()));
    }

    // The rest reuses the first iterator, problem after problem.
    // Solutions that fail their predicates are left out of the ranking.
    sols[1]->problemPredicate = std::make_shared<Predicates::Contraction::SizeMultiple>(0, 128);
    auto partial              = drainRanked(it, &problem);
    EXPECT_EQ(partial.visited, without(full.visited, 1));
    EXPECT_TRUE(std::is_sorted(partial.predictions.begin(), partial.predictions.end()));

    // When every solution is rejected nothing is ranked and nothing runs.
    setHardwarePredicates({0, 1, 2, 3}, false);
    auto none = drainRanked(it, &problem);
    EXPECT_TRUE(none.visited.empty());
    EXPECT_TRUE(reporter->progress.empty());
    EXPECT_FALSE(it.moreSolutionsInProblem());
    EXPECT_NE(none.out.find("no solution supports this problem"), std::string::npos) << none.out;

    // The next problem is ranked again, with nothing left over from the ones before.
    setHardwarePredicates({0, 1, 2, 3}, true);
    auto again = drainRanked(it, &problem);
    EXPECT_EQ(again.visited, partial.visited);
    EXPECT_EQ(again.predictions, partial.predictions);
}

TEST_F(SolutionIteratorModesTest, TopSolutionFormocastRanking)
{
    auto device = analyticalHardware();

    // The best prediction among solutions 0, 1 and 2, from the all-solutions iterator.
    AllSolutionsIterator reference(library, device, 0.0, 0, 3, false, false);
    reference.setReporter(reporter);
    auto expected = drainRanked(reference, &problem);
    ASSERT_EQ(expected.visited.size(), 1u);
    ASSERT_EQ(expected.predictions.size(), 1u);
    int best = expected.visited[0];
    // 0 and 1 tie and the sort is stable, so 1 is never the best.
    ASSERT_TRUE(best == 0 || best == 2) << best;

    // The ranked top iterator runs the single best predicted solution.
    selector->top = {sols[0], sols[1], sols[2]};
    TopSolutionIterator it(library, device, 1.0, 3, false, false, false);
    it.setReporter(reporter);
    auto run = drainRanked(it, &problem);
    EXPECT_EQ(run.visited, (std::vector<int>{best}));
    EXPECT_EQ(run.predictions, expected.predictions);
    ASSERT_FALSE(reporter->progress.empty());
    EXPECT_NE(reporter->progress.back().find("MT0: "), std::string::npos);

    // Threshold 0 keeps only the candidate ranked first, so it shows the sort direction.
    {
        TopSolutionIterator first(library, device, 0.0, 3, false, false, false);
        first.setReporter(reporter);
        auto firstRun = drainRanked(first, &problem);
        EXPECT_EQ(firstRun.visited, (std::vector<int>{best}));
        EXPECT_EQ(firstRun.predictions, expected.predictions);
    }

    // The rest reuses the same iterator, problem after problem.
    // When every candidate is rejected nothing is ranked and nothing runs.
    setHardwarePredicates({0, 1, 2}, false);
    auto none = drainRanked(it, &problem);
    EXPECT_TRUE(none.visited.empty());
    EXPECT_TRUE(reporter->progress.empty());
    EXPECT_FALSE(it.moreSolutionsInProblem());

    // The next problem is ranked again, with nothing left over from the ones before.
    setHardwarePredicates({0, 1, 2}, true);
    auto again = drainRanked(it, &problem);
    EXPECT_EQ(again.visited, (std::vector<int>{best}));
    EXPECT_EQ(again.predictions, expected.predictions);

    // A rejected solution is not ranked.
    setHardwarePredicates({0, 1}, false);
    EXPECT_EQ(drainRanked(it, &problem).visited, (std::vector<int>{2}));
}
