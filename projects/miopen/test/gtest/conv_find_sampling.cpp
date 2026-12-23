// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

template <class T>
struct tensor;
#include "find_db.hpp"
#include <miopen/conv_algo_name.hpp>
#include <miopen/db_disable.hpp>
#include <miopen/solution.hpp>
#include <miopen/conv/solver_finders.hpp>
#include <miopen/utility/modified_z.hpp>

#include <algorithm>
#include <array>
#include <numeric>
#include <vector>

namespace {

struct CPU_ConvFindSampling_NONE : testing::TestWithParam<int>
{
};

} // namespace

TEST_P(CPU_ConvFindSampling_NONE, InterleavesAndKeepsPerSolverRunNumbers)
{
    std::array<int, 3> candidates{0, 1, 2};
    std::array<int, 3> calls{};
    std::vector<int> order;
    miopen::conv::detail::InterleaveSamples(candidates, [&](int id, int run) {
        EXPECT_EQ(run, calls[id]++);
        order.push_back(id);
    });
    EXPECT_EQ(order, (std::vector<int>{0, 0, 1, 1, 2, 2, 0, 1, 2, 0, 0, 1,
                                       1, 2, 2, 0, 1, 2, 0, 0, 1, 1, 2, 2}));
}

TEST_P(CPU_ConvFindSampling_NONE, SpreadsTransientLoadAcrossCandidates)
{
    // Exercise every starting position of a burst lasting three rounds.
    // A block of eight calls can bias the majority of one solver's samples;
    // a pair schedule can do the same for three candidates.
    for(int count : {2, 3, 4})
    {
        const int width = 3 * count;
        const int total = 8 * count;
        std::vector<int> candidates(count);
        std::iota(candidates.begin(), candidates.end(), 0);
        for(int start = 0; start + width <= total; ++start)
            for(int fast : candidates)
            {
                SCOPED_TRACE(testing::Message()
                             << count << " candidates, start=" << start << ", fast=" << fast);
                std::vector<std::vector<float>> samples(count);
                int calls = 0;
                miopen::conv::detail::InterleaveSamples(candidates, [&](int id, int run) {
                    const bool busy = calls >= start && calls < start + width;
                    ++calls;
                    if(run != 0)
                        samples[id].push_back((id == fast ? 59.0f : 60.0f) + (busy ? 10.0f : 0.0f));
                });
                ASSERT_EQ(calls, total);
                for(int id : candidates)
                {
                    ASSERT_EQ(samples[id].size(), 7u);
                    EXPECT_EQ(miopen::median(samples[id]), id == fast ? 59.0f : 60.0f);
                }
            }
    }
}
INSTANTIATE_TEST_SUITE_P(Quick, CPU_ConvFindSampling_NONE, testing::Values(0));

// Find 1.0 returns one result per algorithm. Its winning solver must still
// have the same identity and score when a second handle reads the record.
struct GPU_ConvFindSampling_FP32 : testing::TestWithParam<int>
{
};

TEST_P(GPU_ConvFindSampling_FP32, ReloadsForwardWinner)
{
    using namespace miopen;
    if(env::enabled(MIOPEN_DEBUG_DISABLE_FIND_DB) || IsUserDbDisabled())
        GTEST_SKIP() << "Find DB disabled";

    const TempFile file{"miopen.test.forward_find_sampling"};
    const miopen::FindDbPathOverride override_db{file};
    Handle h;
    ConvolutionDescriptor conv{2, miopenConvolution, miopenPaddingDefault, {1, 1}, {1, 1}, {1, 1}};
    conv.findMode.Set(FindMode::Values::Normal);
    const TensorDescriptor x(miopenFloat, {4, 8, 16, 16}), w(miopenFloat, {16, 8, 3, 3});
    const auto y = conv.GetForwardOutputTensor(x, w);
    const miopen::conv::ProblemDescription problem{x, w, y, conv, miopen::conv::Direction::Forward};
    const std::vector<float> input(x.GetElementSize(), 1), weights(w.GetElementSize(), 1);
    const auto xs    = h.Write(input);
    const auto ws    = h.Write(weights);
    const auto ys    = h.Create(y.GetNumBytes());
    const auto bytes = conv.GetWorkSpaceSize(ExecutionContext{&h}, problem);
    auto work        = bytes > 0 ? h.Create(bytes) : nullptr;
    int count        = 0;
    miopenConvAlgoPerf_t best{};
    conv.FindConvFwdAlgorithm(
        h, x, xs.get(), w, ws.get(), y, ys.get(), 1, &count, &best, work.get(), bytes, false);
    ASSERT_EQ(count, 1);
    ASSERT_GT(best.time, 0);

    const auto key = problem.MakeNetworkConfig();
    Handle reader;
    auto fallback = FallbackPath::WTI;
    const ExecutionContext ctx{&reader};
    const auto rows =
        conv.GetSolutions(ctx, problem, conv.GetSolutionCount(ctx, problem), &fallback);
    ASSERT_TRUE(fallback == FallbackPath::None);
    ASSERT_FALSE(rows.empty());
    // The DB need not preserve insertion order when solvers tie.
    const auto match = std::find_if(rows.begin(), rows.end(), [&](const auto& row) {
        if(row.algorithm != static_cast<miopenConvAlgorithm_t>(best.fwd_algo))
            return false;
        const solver::Id id{row.solution_id};
        const AlgorithmName algo{id.GetAlgo(miopen::conv::Direction::Forward)};
        return h.GetFound1_0SolverId(key, algo) == id.ToString() &&
               h.GetInvoker(key, {}, algo).has_value();
    });
    ASSERT_TRUE(match != rows.end());
    EXPECT_NEAR(match->time, best.time, best.time * 1e-5f);
    EXPECT_NEAR(rows.front().time, best.time, best.time * 1e-5f);
}
INSTANTIATE_TEST_SUITE_P(Standard, GPU_ConvFindSampling_FP32, testing::Values(0));
