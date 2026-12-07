// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <hipdnn_frontend/autotune/AutotuneBenchmark.hpp>
#include <hipdnn_frontend/autotune/AutotuneTypes.hpp>
#include <hipdnn_frontend/autotune/ColdConfirm.hpp>

#include <map>
#include <optional>
#include <vector>

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::autotune::detail;

namespace
{

// A succeeded candidate: plan index = engine id = its position in the sweep.
AutotuneResult candidate(int planIndex, float warmMs, bool succeeded = true)
{
    AutotuneResult r;
    r.engineId = planIndex;
    r.compiledPlanIndex = planIndex;
    r.succeeded = succeeded;
    r.minTimeMs = warmMs;
    r.robustTimeMs = warmMs;
    return r;
}

// Warm times in sweep order; plan 3 is the heuristic's choice and is slow warm.
std::vector<AutotuneResult> sweep()
{
    return {candidate(0, 0.020f),
            candidate(1, 0.010f),
            candidate(2, 0.015f),
            candidate(3, 0.040f),
            candidate(4, 0.012f, /*succeeded=*/false)};
}

std::function<bool(const AutotuneResult&)> heuristicIs(int plan)
{
    return [plan](const AutotuneResult& r) { return r.compiledPlanIndex == plan; };
}

} // namespace

TEST(TestAutotuneColdConfirm, MedianOfOddAndEven)
{
    EXPECT_FLOAT_EQ(medianOf({3.0f, 1.0f, 2.0f}), 2.0f);
    EXPECT_FLOAT_EQ(medianOf({4.0f, 1.0f, 3.0f, 2.0f}), 2.5f);
    EXPECT_FLOAT_EQ(medianOf({5.0f}), 5.0f);
}

TEST(TestAutotuneColdConfirm, SelectsTopKByWarmTimePlusHeuristic)
{
    const auto results = sweep();
    // Fastest two warm are plans 1 and 2; the heuristic (3) is added; the failed 4 never is.
    const auto chosen = selectColdConfirmCandidates(results, 2, true, heuristicIs(3));
    EXPECT_EQ(chosen, (std::vector<size_t>{1, 2, 3}));
}

TEST(TestAutotuneColdConfirm, HeuristicAlreadyInTopKIsNotDuplicated)
{
    const auto results = sweep();
    EXPECT_EQ(selectColdConfirmCandidates(results, 2, true, heuristicIs(1)),
              (std::vector<size_t>{1, 2}));
}

TEST(TestAutotuneColdConfirm, HeuristicOmittedWhenNotRequestedOrFailed)
{
    const auto results = sweep();
    EXPECT_EQ(selectColdConfirmCandidates(results, 2, false, heuristicIs(3)),
              (std::vector<size_t>{1, 2}));
    // The heuristic's candidate failed its warm timing: nothing to add.
    EXPECT_EQ(selectColdConfirmCandidates(results, 2, true, heuristicIs(4)),
              (std::vector<size_t>{1, 2}));
}

TEST(TestAutotuneColdConfirm, OffOrSingleCandidateSelectsNothing)
{
    auto results = sweep();
    EXPECT_TRUE(selectColdConfirmCandidates(results, 0, true, heuristicIs(3)).empty());
    EXPECT_TRUE(
        selectColdConfirmCandidates({candidate(0, 0.01f)}, 2, true, heuristicIs(0)).empty());
}

TEST(TestAutotuneColdConfirm, ConfirmedRankAheadOfUnconfirmedByColdTime)
{
    auto results = sweep();
    AutotuneConfig config;
    config.coldConfirmTopK = 2;
    // Cold order differs from warm: the warm-slowest candidate (the heuristic's) wins cold.
    const std::map<int, float> cold{{1, 0.030f}, {2, 0.028f}, {3, 0.025f}};
    const size_t confirmed
        = applyColdConfirm(results, config, heuristicIs(3), [&](const AutotuneResult& r) {
              return std::optional<float>(cold.at(r.compiledPlanIndex));
          });
    ASSERT_EQ(confirmed, 3u);

    size_t active = 99;
    ASSERT_FALSE(rankAndSelectWinner(results, coldConfirmedRankingConfig(config, confirmed), active)
                     .is_bad());
    EXPECT_EQ(active, 3u);
    // Order: confirmed by cold (3, 2, 1), then the rest by warm (0), then the failed one.
    ASSERT_EQ(results.size(), 5u);
    EXPECT_EQ(results[0].compiledPlanIndex, 3);
    EXPECT_EQ(results[1].compiledPlanIndex, 2);
    EXPECT_EQ(results[2].compiledPlanIndex, 1);
    EXPECT_EQ(results[3].compiledPlanIndex, 0);
    EXPECT_EQ(results[4].succeeded, false);
    // Warm numbers are kept alongside the cold one.
    EXPECT_FLOAT_EQ(results[0].robustTimeMs, 0.040f);
    EXPECT_FLOAT_EQ(results[0].coldTimeMs, 0.025f);
}

TEST(TestAutotuneColdConfirm, FailedColdTimingLeavesCandidateOnWarmRank)
{
    auto results = sweep();
    AutotuneConfig config;
    config.coldConfirmTopK = 2;
    const size_t confirmed
        = applyColdConfirm(results, config, heuristicIs(3), [](const AutotuneResult& r) {
              return r.compiledPlanIndex == 1 ? std::nullopt : std::optional<float>(0.02f);
          });
    EXPECT_EQ(confirmed, 2u);
    EXPECT_FLOAT_EQ(results[1].coldTimeMs, 0.0f);

    size_t active = 99;
    ASSERT_FALSE(rankAndSelectWinner(results, coldConfirmedRankingConfig(config, confirmed), active)
                     .is_bad());
    // Plans 2 and 3 tie cold (stable: sweep order), so plan 2 wins; plan 1 is unconfirmed and
    // follows them even though it is the warm best.
    EXPECT_EQ(active, 2u);
    EXPECT_EQ(results[2].compiledPlanIndex, 1);
}

TEST(TestAutotuneColdConfirm, CustomRankingFnOrdersTheUnconfirmedRest)
{
    auto results = sweep();
    AutotuneConfig config;
    config.coldConfirmTopK = 1;
    // Caller ranking: descending warm time (so the rest follow that order).
    config.rankingFn = [](std::vector<AutotuneResult>& v) {
        std::stable_sort(v.begin(), v.end(), [](const AutotuneResult& a, const AutotuneResult& b) {
            return a.robustTimeMs > b.robustTimeMs;
        });
    };
    const size_t confirmed
        = applyColdConfirm(results, config, heuristicIs(3), [](const AutotuneResult&) {
              return std::optional<float>(0.01f);
          });
    size_t active = 99;
    ASSERT_FALSE(rankAndSelectWinner(results, coldConfirmedRankingConfig(config, confirmed), active)
                     .is_bad());
    // Confirmed: plan 1 (warm best) and heuristic 3, tied cold; base order puts 3 first.
    EXPECT_EQ(active, 3u);
    EXPECT_EQ(results[1].compiledPlanIndex, 1);
    EXPECT_EQ(results[2].compiledPlanIndex, 0); // 0.020 before 2 (0.015) under the caller order
    EXPECT_EQ(results[3].compiledPlanIndex, 2);
}

TEST(TestAutotuneColdConfirm, CapKeepsHeuristicWhenWithinPercentOfWarmBest)
{
    auto results = sweep(); // warm best 0.010 (plan 1); heuristic plan 3 is 0.040
    EXPECT_FALSE(heuristicWithinCap(results, 0.0, heuristicIs(3)));
    EXPECT_FALSE(heuristicWithinCap(results, 100.0, heuristicIs(3))); // 0.040 > 0.020
    EXPECT_TRUE(heuristicWithinCap(results, 300.0, heuristicIs(3))); // 0.040 <= 0.040
    EXPECT_TRUE(heuristicWithinCap(results, 2.0, heuristicIs(1)));
    EXPECT_FALSE(heuristicWithinCap(results, 50.0, heuristicIs(4))); // failed warm: not eligible
    EXPECT_FALSE(heuristicWithinCap({candidate(0, 0.01f)}, 50.0, heuristicIs(0)));

    // Kept: the heuristic ranks first, the rest keep the stock minTimeMs order.
    AutotuneConfig config;
    size_t active = 99;
    ASSERT_FALSE(
        rankAndSelectWinner(results, coldConfirmedRankingConfig(config, 0, heuristicIs(3)), active)
            .is_bad());
    EXPECT_EQ(active, 3u);
    EXPECT_EQ(results[1].compiledPlanIndex, 1);
    EXPECT_EQ(results[2].compiledPlanIndex, 2);
    EXPECT_EQ(results[3].compiledPlanIndex, 0);
}

TEST(TestAutotuneColdConfirm, DefaultsAreOffAndRankingIsUnchanged)
{
    const AutotuneConfig defaults;
    EXPECT_EQ(defaults.coldConfirmTopK, 0);
    EXPECT_EQ(defaults.coldConfirmReps, 3);
    EXPECT_TRUE(defaults.coldConfirmIncludeHeuristic);
    EXPECT_EQ(defaults.coldConfirmScrubBytes, size_t{512} * 1024 * 1024);
    EXPECT_FALSE(defaults.coldConfirmDeviceOnly);
    EXPECT_EQ(defaults.coldConfirmCapPercent, 0.0);
    EXPECT_FALSE(defaults.coldConfirmHeuristicKnobs.has_value());

    // Off: nothing is selected, and with nothing confirmed the config passes through, so
    // ranking is the stock minTimeMs order.
    auto results = sweep();
    EXPECT_TRUE(selectColdConfirmCandidates(results, defaults.coldConfirmTopK, true, heuristicIs(3))
                    .empty());
    AutotuneConfig passthrough = coldConfirmedRankingConfig(defaults, 0);
    EXPECT_FALSE(static_cast<bool>(passthrough.rankingFn));

    auto stock = sweep();
    size_t stockActive = 99;
    ASSERT_FALSE(rankAndSelectWinner(stock, defaults, stockActive).is_bad());
    size_t viaActive = 99;
    ASSERT_FALSE(rankAndSelectWinner(results, passthrough, viaActive).is_bad());
    EXPECT_EQ(stockActive, 1u);
    EXPECT_EQ(viaActive, stockActive);
    for(size_t i = 0; i < stock.size(); ++i)
    {
        EXPECT_EQ(results[i].compiledPlanIndex, stock[i].compiledPlanIndex);
        EXPECT_FLOAT_EQ(results[i].coldTimeMs, 0.0f);
    }
}
