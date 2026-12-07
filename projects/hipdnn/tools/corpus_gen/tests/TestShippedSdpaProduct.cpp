// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file TestShippedSdpaProduct.cpp
 * @brief Checks over the whole categorical product of the shipped SDPA declarations.
 *
 * Each case walks every combination of the forward's product, or runs focused searches past its
 * bound, seconds each, past the quick tier's per-case budget: this binary is in the standard
 * tier (test_categories.yaml).
 */

#include <gtest/gtest.h>

#include <hipdnn_corpus_gen/ProblemSpace.hpp>
#include <hipdnn_corpus_gen/RegimeFocus.hpp>
#include <hipdnn_corpus_gen/RegimeLabel.hpp>

#include "OperationsDir.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <variant>
#include <vector>

namespace hipdnn_corpus_gen
{
namespace
{

OperationMetadata shippedSdpa()
{
    return test::shippedOperation("sdpa_fwd");
}

const ProblemOracle SERVES_EVERYTHING = [](const ProblemPoint&) { return true; };

using test::focusedSearchRequest;
using test::SDPA_FWD_COMBINATIONS;

} // namespace

TEST(TestProblemSpace, TheConstraintEmptyCombinationsAreCountedOverTheWholeProductPastTheBound)
{
    // The sample stops once it holds 1024 combinations that can hold a problem; the count of
    // those that cannot covers the product the walk did not reach too.
    const auto metadata = test::shippedOperation("sdpa_fwd");
    const auto live = [&metadata](const ProblemPoint& combination) {
        return !detail::excludedByCategoricals(metadata, combination);
    };
    size_t total = 0;
    const auto everything = detail::categoricalCombinations(metadata.parameters, 0, 0, total);
    const auto empty = static_cast<size_t>(
        std::count_if(everything.begin(), everything.end(), [&](const ProblemPoint& combination) {
            return !live(combination);
        }));
    ASSERT_GT(empty, 0U);

    size_t sampledTotal = 0;
    size_t counted = 0;
    const auto sampled = detail::categoricalCombinations(metadata.parameters,
                                                         ExplorationRequest{}.maxCombinations,
                                                         ExplorationRequest{}.seed,
                                                         sampledTotal,
                                                         live,
                                                         {},
                                                         &counted);
    EXPECT_EQ(sampled.size(), ExplorationRequest{}.maxCombinations);
    EXPECT_EQ(counted, empty);

    size_t underTheBound = 0;
    detail::categoricalCombinations(
        metadata.parameters, 0, 0, sampledTotal, live, test::narrowSdpaFwdKeeps(), &underTheBound);
    EXPECT_EQ(underTheBound, 2U);

    ExplorationRequest request;
    request.pointsPerCombination = 1;
    request.budgetPerCombination = 50;
    request.probeBudget = 25;
    const auto corpus
        = exploreProblemSpace(metadata, request, [](const ProblemPoint&) { return false; });
    EXPECT_EQ(corpus.categoricalTotal, total);
    EXPECT_EQ(corpus.categoricalConstraintEmpty, empty);
    EXPECT_EQ(corpus.categoricalNotExplored, total - empty - corpus.combinations.size())
        << "the combinations that can hold a problem and the bound left out";
}

TEST(TestProblemSpace, SizesAreRakedOverTheCombinationsThatCanHoldAProblem)
{
    // (alignment bottom_right, non-causal, window none) is empty by the declaration's own
    // constraints, while its windowed twins are not, so sizes taken as a product of weights over
    // every combination leave window none under its declared 50%. The forms empty more: a scale
    // the form does not state (scale_unset, scale_tensor) other than inv_sqrt_d, a ragged
    // form over a layout that is not token-major (bshd, qkv_packed), ALiBi under anything but a
    // causal top-left mask, a paged cache that is not BSHD, and a sink type other than FLOAT
    // outside the sink form or unequal to Q's; and a fused QKV projection is square, so its
    // diagonal is anchored top-left. The raking has to hold all five weighted facets (dtype,
    // value_head_dim, layout, scale, window) at once over what is left. The form and the sink
    // type are not weighted.
    const auto metadata = test::shippedOperation("sdpa_fwd");

    size_t total = 0;
    const auto combinations = detail::categoricalCombinations(metadata.parameters, 0, 0, total);
    ASSERT_EQ(combinations.size(), SDPA_FWD_COMBINATIONS);
    const auto sizes = detail::combinationSizes(metadata, combinations);

    double all = 0.0;
    std::map<std::string, double> window;
    std::map<std::string, double> layout;
    std::map<std::string, double> scale;
    std::map<std::string, double> valueHeadDim;
    std::map<std::string, double> dtype;
    std::map<std::string, double> form;
    size_t empty = 0;
    for(size_t i = 0; i < combinations.size(); ++i)
    {
        const auto& c = combinations[i];
        const auto text = [&c](const char* name) { return std::get<std::string>(c.at(name)); };
        const bool scaleIgnored = text("form") == "scale_unset" || text("form") == "scale_tensor";
        const bool causal = std::get<bool>(c.at("is_causal"));
        const bool emptyByDeclaration
            = (text("alignment") == "bottom_right" && !causal && text("window") == "none")
              || (scaleIgnored && text("scale") != "inv_sqrt_d")
              || (text("form") == "ragged" && text("layout") != "bshd"
                  && text("layout") != "qkv_packed")
              || (text("form") == "alibi" && (!causal || text("alignment") != "top_left"))
              || (text("form") == "paged" && text("layout") != "bshd")
              || (text("layout") == "qkv_packed" && text("alignment") == "bottom_right")
              || (text("sink_dtype") != "fp32"
                  && (text("form") != "sink" || text("sink_dtype") != text("dtype")));
        if(emptyByDeclaration)
        {
            EXPECT_EQ(sizes[i], 0.0) << detail::describe(c);
            ++empty;
        }
        else
        {
            EXPECT_GT(sizes[i], 0.0) << detail::describe(c);
        }
        all += sizes[i];
        window[text("window")] += sizes[i];
        layout[text("layout")] += sizes[i];
        scale[text("scale")] += sizes[i];
        valueHeadDim[text("value_head_dim")] += sizes[i];
        dtype[text("dtype")] += sizes[i];
        form[text("form")] += sizes[i];
    }
    // Per form and sink type, 6720 combinations: 420 are the bottom_right, non-causal, no-window
    // sixteenth of the product, and qkv_packed at bottom_right, a tenth, adds the 588 of its 672
    // not already among them. Five forms leave it at that; scale_unset and scale_tensor also lose
    // the 4480 whose scale is not inv_sqrt_d (672 of them already counted), ragged the 4032 whose
    // layout is not token-major (252 already in the 420), alibi every combination but the
    // causal top-left quarter (5040, the 1008 among them), and paged the 5376 that are not BSHD
    // (the 84 BSHD ones of the 420 stay empty): at the FLOAT sink type
    // 5 * 1008 + 2 * (4480 + 1008 - 672) + (4032 + 1008 - 252) + 5040 + (5376 + 84) = 29960, and
    // the same at each other. The fp16 and bf16 sink types are empty everywhere else too, but
    // for the sink form's 816 live combinations of that dtype each:
    // 3 * 29960 + 2 * (67200 - 29960) - 2 * 816 = 162728.
    EXPECT_EQ(empty, 162728U);
    EXPECT_NEAR(window["none"] / all, 0.5, 1e-6);
    EXPECT_NEAR(window["local_128"] / all, 1.0 / 6.0, 1e-6);
    EXPECT_NEAR(layout["bshd"] / all, 2.0 / 6.0, 1e-6);
    EXPECT_NEAR(layout["kv_bhsd"] / all, 1.0 / 6.0, 1e-6);
    EXPECT_NEAR(layout["qkv_packed"] / all, 1.0 / 6.0, 1e-6);
    EXPECT_NEAR(scale["inv_sqrt_d"] / all, 0.5, 1e-6);
    EXPECT_NEAR(valueHeadDim["same"] / all, 0.75, 1e-6);
    // The weights of dtype, 8:8:8:1:1:2:1 over fp16, bf16, fp32 and the four fp8 encodings, hold
    // however the other facets are cut: the three wider types at 8/29 each, fp8 together at 5/29
    // and the one gfx942 serves, fp8_e4m3_fnuz, at twice any other encoding.
    EXPECT_NEAR(dtype["fp16"] / all, 8.0 / 29.0, 1e-6);
    EXPECT_NEAR(dtype["bf16"] / all, 8.0 / 29.0, 1e-6);
    EXPECT_NEAR(dtype["fp32"] / all, 8.0 / 29.0, 1e-6);
    EXPECT_NEAR(dtype["fp8_e4m3_fnuz"] / all, 2.0 / 29.0, 1e-6);
    EXPECT_NEAR(dtype["fp8_e4m3"] / all, 1.0 / 29.0, 1e-6);
    EXPECT_NEAR(dtype["fp8_e5m2"] / all, 1.0 / 29.0, 1e-6);
    EXPECT_NEAR(dtype["fp8_e5m2_fnuz"] / all, 1.0 / 29.0, 1e-6);
    // The form carries no weight: a form's share is its share of the combinations that can hold
    // a problem, less for the five that the declaration's constraints leave fewer of than the
    // other five (those hold 5712 of their 20160 combinations each; scale_unset and scale_tensor
    // 1904, ragged 1932, alibi 1680 and paged 1260) and more for sink (7344: its fp16 and bf16
    // graphs once more with the sink in Q's type), and no form is left out: paged, the fewest,
    // holds about 0.038.
    EXPECT_TRUE(metadata.find("form")->weights.empty());
    for(const auto& [name, held] : form)
    {
        EXPECT_GT(held / all, 0.035) << name;
    }
    EXPECT_GT(form["sink"], form["scale_unset"]);
    EXPECT_GT(form["sink"], form["ragged"]);
    // The mean over combinations that can hold a problem is 1, as it is for unweighted ones.
    EXPECT_NEAR(all, static_cast<double>(combinations.size() - empty), 1e-6);
}

TEST(TestRegimeFocus, PastTheBoundTheFocusSearchesTheMainPassSampleForItsSeed)
{
    // The forward's combinations are past the bound, so the lanes are a sample; under
    // the request's seed it is the main pass's sample, and another seed samples others.
    const auto metadata = shippedSdpa();
    std::string error;
    const auto focus = compileRegimeFocus(metadata, "decode_long_mha", error);
    ASSERT_TRUE(focus.has_value()) << error;

    const auto lanesSearched = [&](uint64_t seed) {
        const auto request = focusedSearchRequest(seed);
        size_t total = 0;
        const auto sample = detail::categoricalCombinations(
            metadata.parameters,
            request.maxCombinations,
            request.seed,
            total,
            [&metadata](const ProblemPoint& combination) {
                return !detail::excludedByCategoricals(metadata, combination);
            },
            request.keep);
        EXPECT_GT(total, request.maxCombinations);
        std::set<std::string> sampled;
        for(const auto& combination : sample)
        {
            sampled.insert(detail::describe(combination));
        }
        std::set<std::string> searched;
        const ProblemOracle record = [&](const ProblemPoint& point) {
            ProblemPoint lane;
            for(const auto& [name, value] : sample.front())
            {
                lane[name] = point.at(name);
            }
            const auto key = detail::describe(lane);
            EXPECT_EQ(sampled.count(key), 1U) << "seed " << seed << " searched " << key;
            searched.insert(key);
            return true;
        };
        exploreRegime(metadata, *focus, request, 40, record, {}, {});
        return searched;
    };

    const auto one = lanesSearched(1);
    const auto two = lanesSearched(2);
    ASSERT_FALSE(one.empty());
    EXPECT_NE(one, two);
}

namespace
{

/// Each shipped attention declaration (forward and backward), whose weighted facets differ.
class TestShippedValueWeights : public ::testing::TestWithParam<std::string>
{
};

} // namespace

TEST_P(TestShippedValueWeights,
       AFocusedSearchRealisesTheDeclaredValueWeightsAndProbesOnlyTheLanesItNeeds)
{
    // layout 2:1:1:1:1, scale 2:1:1, window 3:1:1:1 and value_head_dim 3:1 in both (and, in the
    // forward only, dtype 8:8:8:1:1:2:1, which the shares below do not test); the form is
    // unweighted. The regime quota and floor path splits its need over categorical lanes, so a
    // lane-even split would make every value even (bshd 1/4 here, window none 1/4) however the
    // main search is weighted.
    const auto metadata = test::shippedOperation(GetParam());
    std::string error;
    const auto focus = compileRegimeFocus(metadata, "decode_long_mha", error);
    ASSERT_TRUE(focus.has_value()) << error;
    const auto request = focusedSearchRequest(5);

    constexpr size_t ROWS = 2400;
    const auto found = exploreRegime(metadata, *focus, request, ROWS, SERVES_EVERYTHING, {}, {});

    ASSERT_GE(found.problems.size(), ROWS);
    // The scale is a free facet only under the forms that state one: scale_unset and
    // scale_tensor take inv_sqrt_d, a constraint holds it there. The declared 1/2 is realised
    // over every point, so over every point the weighted and the unweighted share both fall
    // within the tolerance of 0.5 (about 0.5 and 0.47 in sdpa_bwd). Among the points whose form states
    // the scale the weight is what remains once the forced share, the rows of those two forms,
    // is taken out. The lanes are a seeded sample of the combinations, so the realised share
    // moves with the seed: over seeds 1 to 8 it fell within 0.034 of the weighted share in both
    // declarations, inside the tolerance below; the weighted share must also be nearer than the
    // unweighted 1/3, which in sdpa_bwd can sit as close as 0.05.
    const auto* formParameter = metadata.find("form");
    ASSERT_NE(formParameter, nullptr);
    EXPECT_TRUE(formParameter->weights.empty()) << "the forms are even strata, not weighted";
    const auto forcedRows = static_cast<double>(
        std::count_if(found.problems.begin(), found.problems.end(), [](const ProblemPoint& point) {
            const auto& form = std::get<std::string>(point.at("form"));
            return form == "scale_unset" || form == "scale_tensor";
        }));
    const auto forced = forcedRows / static_cast<double>(found.problems.size());
    const auto statedInvSqrtD = (0.5 - forced) / (1.0 - forced);
    const auto shareOf
        = [&found](const std::string& parameter, const std::string& value, bool statesScale) {
              size_t held = 0;
              size_t counted = 0;
              for(const auto& point : found.problems)
              {
                  const auto& form = std::get<std::string>(point.at("form"));
                  if(statesScale && (form == "scale_unset" || form == "scale_tensor"))
                  {
                      continue;
                  }
                  ++counted;
                  held += std::get<std::string>(point.at(parameter)) == value ? 1 : 0;
              }
              return static_cast<double>(held) / static_cast<double>(counted);
          };
    // A decode regime holds no qkv_packed graph (a fused QKV projection is self-attention, and a
    // decode step has one query against a long cache), so the layouts left share 2:1:1:1.
    EXPECT_NEAR(shareOf("layout", "bshd", false), 0.4, 0.05);
    EXPECT_NEAR(shareOf("layout", "bhsd", false), 0.2, 0.05);
    EXPECT_NEAR(shareOf("scale", "inv_sqrt_d", false), 0.5, 0.1);
    const auto stated = shareOf("scale", "inv_sqrt_d", true);
    EXPECT_NEAR(stated, statedInvSqrtD, 0.045);
    EXPECT_LT(std::abs(stated - statedInvSqrtD), std::abs(stated - (1.0 / 3.0)))
        << "the stated scales are nearer an even split than the declared weight";
    // No form is starved. The three that fewer combinations can hold sit below an even share by
    // construction: scale_unset and scale_tensor take inv_sqrt_d only (half the scale weight),
    // and ragged the token-major layouts only (bshd's 2 of 5 here, with no qkv_packed in a
    // decode regime). Around that the sampled lanes vary by a fifth, so each form is held to a
    // quarter of an even share; a stride that aliased a form away left it none.
    for(const auto& form : formParameter->values)
    {
        EXPECT_GE(shareOf("form", form, false),
                  0.25 / static_cast<double>(formParameter->values.size()))
            << form;
    }
    EXPECT_NEAR(shareOf("window", "none", false), 0.5, 0.1);
    EXPECT_NEAR(shareOf("window", "local_128", false), 1.0 / 6.0, 0.08);
    EXPECT_NEAR(shareOf("value_head_dim", "same", false), 0.75, 0.08);

    // A floor of 60 needs at most 60 lanes of the declared lanes; running each of them once would
    // cost its whole budget.
    const auto few = exploreRegime(metadata, *focus, request, 60, SERVES_EVERYTHING, {}, {});
    ASSERT_GE(few.problems.size(), 60u);
    size_t total = 0;
    const auto lanes = detail::categoricalCombinations(
                           metadata.parameters,
                           request.maxCombinations,
                           request.seed,
                           total,
                           [&metadata](const ProblemPoint& combination) {
                               return !detail::excludedByCategoricals(metadata, combination);
                           },
                           request.keep)
                           .size();
    EXPECT_LT(few.proposed, static_cast<int64_t>(lanes) * request.budgetPerCombination / 8)
        << "proposed " << few.proposed << " over " << lanes << " lanes";
}

INSTANTIATE_TEST_SUITE_P(SdpaDeclarations,
                         TestShippedValueWeights,
                         ::testing::Values("sdpa_fwd", "sdpa_bwd"));

TEST(TestRegimeFocus, EveryRegimeDrawsItsOwnLanesInItsOwnOrder)
{
    // Lane order comes from tie keys; with only the seed in them every regime would try the same
    // lanes first and a sparse regime would be built from the same few each time.
    const auto metadata = shippedSdpa();
    const auto request = focusedSearchRequest(1);

    const auto firstLanes = [&](const std::string& regime) {
        std::string error;
        const auto focus = compileRegimeFocus(metadata, regime, error);
        EXPECT_TRUE(focus.has_value()) << error;
        std::vector<std::string> order;
        const ProblemOracle record = [&order](const ProblemPoint& point) {
            ProblemPoint lane;
            for(const auto* name : {"is_causal",
                                    "alignment",
                                    "dtype",
                                    "generate_stats",
                                    "layout",
                                    "scale",
                                    "window",
                                    "form"})
            {
                lane[name] = point.at(name);
            }
            const auto key = detail::describe(lane);
            if(std::find(order.begin(), order.end(), key) == order.end())
            {
                order.push_back(key);
            }
            return true;
        };
        exploreRegime(metadata, *focus, request, 40, record, {}, {});
        return order;
    };

    const auto a = firstLanes("decode_long_mha");
    const auto b = firstLanes("decode_long_mqa");
    ASSERT_GE(a.size(), 5U);
    ASSERT_GE(b.size(), 5U);
    EXPECT_NE(std::vector<std::string>(a.begin(), a.begin() + 5),
              std::vector<std::string>(b.begin(), b.begin() + 5));
}

} // namespace hipdnn_corpus_gen
