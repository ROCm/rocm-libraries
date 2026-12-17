// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file TestShippedSdpaProduct.cpp
 * @brief Checks over the whole categorical product of the shipped SDPA declarations.
 *
 * Each case walks every combination of the declarations' products, generates a first pass of a
 * few thousand problems, or runs focused searches past the bound, seconds each, past the quick
 * tier's per-case budget: this binary is in the standard tier (test_categories.yaml).
 */

#include <gtest/gtest.h>

#include <hipdnn_corpus_gen/PoolAssembly.hpp>
#include <hipdnn_corpus_gen/ProblemSpace.hpp>
#include <hipdnn_corpus_gen/RegimeFocus.hpp>
#include <hipdnn_corpus_gen/RegimeLabel.hpp>

#include "OperationsDir.hpp"
#include <algorithm>
#include <climits>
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

int64_t at(const ProblemPoint& point, const std::string& name)
{
    const auto found = point.find(name);
    return found == point.end() ? 0 : std::get<int64_t>(found->second);
}

/// The shipped attention declarations, forward and backward.
class TestShippedSdpaCorpus : public ::testing::TestWithParam<std::string>
{
};

using test::expectEveryValueNearItsDueShare;
using test::focusedSearchRequest;
using test::SDPA_BWD_COMBINATIONS;
using test::SDPA_FWD_COMBINATIONS;

} // namespace

TEST(TestShippedSdpaProduct, EveryShippedSdpaCombinationIsExploredAndNoDeclaredValueIsDropped)
{
    // Past maxCombinations the product is sampled, which the manifest reports as skipped
    // combinations. Neither direction fits under it, with the optional forms crossed with every
    // facet, so what each must keep is every declared value of every categorical parameter, and
    // every value pair of the weighted facets and the form: a model trained on the corpus has
    // seen each one (RFC 0019 section 5.2), and `--form-floor` finds a form among them. The
    // sample is drawn from the combinations that can hold a problem.
    for(const std::string operation : {"sdpa_fwd", "sdpa_bwd"})
    {
        const auto metadata = test::shippedOperation(operation);

        size_t total = 0;
        const auto all = detail::categoricalCombinations(metadata.parameters, 0, 0, total);
        EXPECT_EQ(all.size(), total) << operation;
        // is_causal 2 x alignment 2 x dtype (the forward's 7, the backward's 3) x value_head_dim
        // 2 x layout (the forward's 6, the backward's 5) x scale 3 x window (the forward's 6, the
        // backward's 4) x sink_dtype 3, then the forward's 10 forms, generate_stats 2, bias_dtype
        // 2 and bias_shape 5, the backward's 11 forms.
        EXPECT_EQ(total, operation == "sdpa_fwd" ? SDPA_FWD_COMBINATIONS : SDPA_BWD_COMBINATIONS)
            << operation;

        size_t sampledTotal = 0;
        const auto sampled = detail::categoricalCombinations(
            metadata.parameters,
            ExplorationRequest{}.maxCombinations,
            ExplorationRequest{}.seed,
            sampledTotal,
            [&metadata](const ProblemPoint& combination) {
                return !detail::excludedByCategoricals(metadata, combination);
            });
        EXPECT_EQ(sampledTotal, total) << operation;
        EXPECT_EQ(sampled.size(), ExplorationRequest{}.maxCombinations) << operation;
        for(const auto& combination : sampled)
        {
            EXPECT_FALSE(detail::excludedByCategoricals(metadata, combination))
                << detail::describe(combination);
        }
        // No triple of the weighted facets is left out.
        std::set<std::string> triples;
        for(const auto& combination : sampled)
        {
            triples.insert(std::get<std::string>(combination.at("layout")) + "/"
                           + std::get<std::string>(combination.at("scale")) + "/"
                           + std::get<std::string>(combination.at("window")));
        }
        // layout (the forward's 6, with batch_slice; the backward's 5) x scale 3 x window (the
        // forward's 6, with local_512 and local_2048; the backward's 4).
        EXPECT_EQ(triples.size(), operation == "sdpa_fwd" ? 108U : 60U) << operation;
        // Every form holds its share of the combinations that can hold a problem, less at most
        // four standard deviations.
        // A stride through the product ties some digits together: sdpa_fwd's 23040 at a stride
        // of 14239 held 1 scale_unset combination where 56 were due, scale_unset's one scale
        // being a value of the digit the stride had tied to its own.
        std::vector<ProblemPoint> live;
        std::copy_if(
            all.begin(), all.end(), std::back_inserter(live), [&](const ProblemPoint& combination) {
                return !detail::excludedByCategoricals(metadata, combination);
            });
        expectEveryValueNearItsDueShare(live, sampled, "form", operation);
        for(const auto& parameter : metadata.parameters)
        {
            for(const auto& value : parameter.enumerable())
            {
                EXPECT_TRUE(std::any_of(
                    sampled.begin(),
                    sampled.end(),
                    [&](const ProblemPoint& point) { return point.at(parameter.name) == value; }))
                    << operation << " dropped " << parameter.name;
            }
        }
    }
}

TEST(TestShippedSdpaProduct, TheSampledCombinationsAreTheSeedsOwn)
{
    // Past the bound a seed reproduces its own sample and another seed samples other
    // combinations, so a corpus regenerated under a new seed reaches combinations the first did
    // not. Keyed by its round number alone, the walk gave every seed the same 1024 of the
    // forward's 38872 combinations that can hold a problem. Each seed's sample keeps every
    // form at half its due share or more, as the default seed's does.
    for(const std::string operation : {"sdpa_fwd", "sdpa_bwd"})
    {
        const auto metadata = test::shippedOperation(operation);
        const auto live = [&metadata](const ProblemPoint& combination) {
            return !detail::excludedByCategoricals(metadata, combination);
        };
        size_t total = 0;
        const auto all = detail::categoricalCombinations(metadata.parameters, 0, 0, total);
        std::vector<ProblemPoint> liveCombinations;
        std::copy_if(all.begin(), all.end(), std::back_inserter(liveCombinations), live);

        const auto sample = [&](uint64_t seed) {
            size_t sampledTotal = 0;
            const auto sampled
                = detail::categoricalCombinations(metadata.parameters,
                                                  ExplorationRequest{}.maxCombinations,
                                                  seed,
                                                  sampledTotal,
                                                  live);
            std::set<std::string> described;
            for(const auto& combination : sampled)
            {
                described.insert(detail::describe(combination));
            }
            expectEveryValueNearItsDueShare(
                liveCombinations, sampled, "form", operation + " seed " + std::to_string(seed));
            return described;
        };

        const auto first = sample(1);
        EXPECT_EQ(sample(1), first) << operation << ": a seed reproduces its sample";
        for(const uint64_t seed : {uint64_t{2}, uint64_t{3}})
        {
            const auto other = sample(seed);
            std::vector<std::string> shared;
            std::set_intersection(
                first.begin(), first.end(), other.begin(), other.end(), std::back_inserter(shared));
            // Two independent samples of 1024 from 11790 or more (the backward's live
            // combinations; the forward has 38872) share about 100 at most.
            EXPECT_LT(shared.size(), first.size() / 4)
                << operation << " seeds 1 and " << seed << " share " << shared.size() << " of "
                << first.size() << " combinations";
        }
    }
}

TEST(TestShippedSdpaProduct,
     TheConstraintEmptyCombinationsAreCountedOverTheWholeProductPastTheBound)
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

TEST(TestShippedSdpaProduct, TheCutOfTheShippedForwardStaysEvenOverTheFormsBesideTheBiasFacets)
{
    // Only the bias form reads bias_dtype and bias_shape, and only the sink form the sink types
    // other than FLOAT, so equal shares of them are out of reach beside equal forms and the
    // raking must give some unweighted parameters up. They have to be those facets, never
    // `form`: weighGroups keeps the form axis, the stratum of the cut, for last, whatever the
    // rarest value of the facets it leaves out.
    const auto metadata = test::shippedOperation("sdpa_fwd");
    const auto live = [&metadata](const ProblemPoint& combination) {
        return !detail::excludedByCategoricals(metadata, combination);
    };
    for(const uint64_t seed : {uint64_t{0}, uint64_t{1}, uint64_t{2}})
    {
        size_t total = 0;
        const auto sampled = detail::categoricalCombinations(
            metadata.parameters, ExplorationRequest{}.maxCombinations, seed, total, live);
        std::vector<PoolEntry> pool;
        for(const auto& combination : sampled)
        {
            PoolEntry entry;
            entry.point = combination;
            pool.push_back(std::move(entry));
        }

        const auto weighing = weighGroups(pool, metadata);

        EXPECT_TRUE(weighing.weighed);
        // The premise: equal shares are out of reach, so something is given up. An empty list
        // would make the loop below pass without checking anything.
        EXPECT_FALSE(weighing.uneven.empty()) << "seed " << seed;
        for(const auto& name : weighing.uneven)
        {
            EXPECT_TRUE(name == "sink_dtype" || name == "bias_dtype" || name == "bias_shape")
                << name << " seed " << seed;
        }
        EXPECT_NE(std::count(weighing.uneven.begin(), weighing.uneven.end(), "bias_dtype")
                      + std::count(weighing.uneven.begin(), weighing.uneven.end(), "bias_shape"),
                  0)
            << "the bias facets are the ones given up, seed " << seed;
        std::map<std::string, double> form;
        double all = 0.0;
        for(const auto& entry : pool)
        {
            form[std::get<std::string>(entry.point.at("form"))] += entry.weight;
            all += entry.weight;
        }
        ASSERT_EQ(form.size(), 10U) << "seed " << seed;
        for(const auto& [name, held] : form)
        {
            EXPECT_NEAR(held / all, 1.0 / 10.0, 1e-3) << name << " seed " << seed;
        }
    }
}

TEST(TestShippedSdpaProduct, SizesAreRakedOverTheCombinationsThatCanHoldAProblem)
{
    // (alignment bottom_right, non-causal, window none) is empty by the declaration's own
    // constraints, while its windowed twins are not, so sizes taken as a product of weights over
    // every combination leave window none under its declared three eighths. The forms empty more: a scale
    // the form does not state (scale_unset, scale_tensor) other than inv_sqrt_d, a ragged
    // form over a layout that is not token-major (bshd, qkv_packed), ALiBi under anything but a
    // causal top-left mask, a paged cache that is not BSHD, and a sink type other than FLOAT
    // outside the sink form or unequal to Q's, and a bias type or shape other than the defaults
    // outside the bias form; and a fused QKV projection is square, so its diagonal is anchored
    // top-left. The raking has to hold all five weighted facets (dtype, value_head_dim, layout,
    // scale, window) at once over what is left. The form, the sink type and the bias's dtype and
    // shape are not weighted.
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
                  && (text("form") != "sink" || text("sink_dtype") != text("dtype")))
              || (text("form") != "bias"
                  && (text("bias_dtype") != "same" || text("bias_shape") != "plane"));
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
    // Per form, sink type and bias variant, 12096 combinations: 504 are the bottom_right,
    // non-causal, no-window twenty-fourth of the product, and qkv_packed at bottom_right, a
    // twelfth, adds the 924 of its 1008 not already among them. Five forms leave it at that,
    // 1428; scale_unset and scale_tensor also lose the 8064 whose scale is not inv_sqrt_d (952
    // of them already counted), ragged the 8064 whose layout is not token-major (336 already in
    // the 504), alibi every combination but the causal top-left quarter (9072, the 1428 among
    // them), and paged the 10080 that are not BSHD (the 84 BSHD ones of the 504 stay empty):
    // 1428, 8540, 9156, 9072 and 10164 empty, so 10668, 3556, 2940, 3024 and 1932 live. At the
    // FLOAT sink type and the default bias (same, plane) the nine forms that read no bias facet
    // hold 4 * 10668 + 2 * 3556 + 2940 + 3024 + 1932 = 57680 combinations that can hold a
    // problem, and the bias form holds 10 * 10668 = 106680, one for each of its ten variants. The
    // fp16 and bf16 sink types are empty everywhere else too, but for the sink form's 1524 live
    // combinations of that dtype each. So 57680 + 106680 + 2 * 1524 = 167408 can hold a problem
    // and 3628800 - 167408 = 3461392 cannot.
    EXPECT_EQ(empty, 3461392U);
    // window: none 3, each of the five windows 1, so none holds three eighths and each window
    // an eighth.
    EXPECT_NEAR(window["none"] / all, 3.0 / 8.0, 1e-6);
    EXPECT_NEAR(window["local_128"] / all, 1.0 / 8.0, 1e-6);
    EXPECT_NEAR(window["local_512"] / all, 1.0 / 8.0, 1e-6);
    EXPECT_NEAR(window["local_2048"] / all, 1.0 / 8.0, 1e-6);
    EXPECT_NEAR(layout["bshd"] / all, 2.0 / 7.0, 1e-6);
    EXPECT_NEAR(layout["kv_bhsd"] / all, 1.0 / 7.0, 1e-6);
    EXPECT_NEAR(layout["qkv_packed"] / all, 1.0 / 7.0, 1e-6);
    EXPECT_NEAR(layout["batch_slice"] / all, 1.0 / 7.0, 1e-6);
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
    // other four base forms (those hold 10668 of their 36288 combinations each; scale_unset and
    // scale_tensor 3556, ragged 2940, alibi 3024 and paged 1932), more for sink (13716: its fp16
    // and bf16 graphs once more with the sink in Q's type) and most for bias (106680: ten
    // variants to the others' one, about 0.64 of the raw sizes), and no form is left out: paged,
    // the fewest, holds about 0.012. The pool assembly evens the forms out afterwards
    // (PoolAssembly.hpp).
    EXPECT_TRUE(metadata.find("form")->weights.empty());
    EXPECT_TRUE(metadata.find("bias_dtype")->weights.empty());
    EXPECT_TRUE(metadata.find("bias_shape")->weights.empty());
    for(const auto& [name, held] : form)
    {
        EXPECT_GT(held / all, 0.01) << name;
    }
    EXPECT_GT(form["sink"], form["scale_unset"]);
    EXPECT_GT(form["sink"], form["ragged"]);
    // The mean over combinations that can hold a problem is 1, as it is for unweighted ones.
    EXPECT_NEAR(all, static_cast<double>(combinations.size() - empty), 1e-6);
}

TEST(TestShippedSdpaProduct, PastTheBoundTheFocusSearchesTheMainPassSampleForItsSeed)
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
    // layout 2:1:1:1:1 (the forward's 2:1:1:1:1:1, with batch_slice), scale 2:1:1, window 3:1:1:1
    // (the forward's 3:1:1:1:1:1, with local_512 and local_2048) and value_head_dim 3:1 in both
    // (and, in the forward only, dtype 8:8:8:1:1:2:1, which the shares below do not test); the
    // form, sink_dtype, bias_dtype and bias_shape are unweighted. The regime quota and floor path
    // splits its need over categorical lanes, so a lane-even split would make every value even
    // (bshd 1/4 here, 1/5 in the forward, window none 1/4 here, 1/6 in the forward) however the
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
    // decode step has one query against a long cache), so the layouts left share 2:1:1:1 in the
    // backward and 2:1:1:1:1 in the forward, which also declares batch_slice.
    const bool forward = GetParam() == "sdpa_fwd";
    EXPECT_NEAR(shareOf("layout", "bshd", false), forward ? 1.0 / 3.0 : 0.4, 0.05);
    EXPECT_NEAR(shareOf("layout", "bhsd", false), forward ? 1.0 / 6.0 : 0.2, 0.05);
    EXPECT_NEAR(shareOf("scale", "inv_sqrt_d", false), 0.5, 0.1);
    const auto stated = shareOf("scale", "inv_sqrt_d", true);
    EXPECT_NEAR(stated, statedInvSqrtD, 0.045);
    EXPECT_LT(std::abs(stated - statedInvSqrtD), std::abs(stated - (1.0 / 3.0)))
        << "the stated scales are nearer an even split than the declared weight";
    // No form is starved. The three that fewer combinations can hold sit below an even share by
    // construction: scale_unset and scale_tensor take inv_sqrt_d only (half the scale weight),
    // and ragged the token-major layouts only (bshd's 2 of 5 here, 2 of 6 in the forward, with no
    // qkv_packed in a decode regime). The forward's bias form also holds ten variants (bias_dtype
    // x bias_shape) to the others' one and the forms are not evened here, so it takes most of the
    // rows and the smallest forms (alibi, paged) a fraction of a per cent. Around that the
    // sampled lanes vary by a fifth, so the backward's forms are held to a quarter of an even
    // share and the forward's to 0.2% (about 5 of the 2400 rows); a stride that aliased a form
    // away left it none.
    const double formFloor
        = forward ? 0.002 : 0.25 / static_cast<double>(formParameter->values.size());
    for(const auto& form : formParameter->values)
    {
        EXPECT_GE(shareOf("form", form, false), formFloor) << form;
    }
    EXPECT_NEAR(shareOf("window", "none", false), forward ? 3.0 / 8.0 : 0.5, 0.1);
    EXPECT_NEAR(shareOf("window", "local_128", false), forward ? 1.0 / 8.0 : 1.0 / 6.0, 0.08);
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

TEST(TestShippedSdpaProduct, EveryRegimeDrawsItsOwnLanesInItsOwnOrder)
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

TEST_P(TestShippedSdpaCorpus, CorpusCoversHeadDimsLayoutsAndSequenceRelationsAModelUses)
{
    // The corpus must hold real heads (a head_dim drawn log-uniformly from 1 puts 43% of rows at
    // D <= 16, none of them a real head), every declared layout, and cross attention
    // (seqlen_q > seqlen_k).
    const auto metadata = test::shippedOperation(GetParam());

    // The first pass draws a number of points for each live combination of the unweighted
    // parameters (is_causal, alignment, form, sink_dtype, and dtype in the backward;
    // generate_stats, bias_dtype and bias_shape in the forward). The forward weights dtype, which splits the budget where an
    // unweighted one multiplies it, so the default 50 points give it about 4300 rows; the
    // backward's 20 give about 2700. Both hold the shares below over seeds 0 to 20 (measured
    // floors in the comment there) at a fraction of the cost of a larger first pass.
    ExplorationRequest request;
    request.seed = 9;
    request.pointsPerCombination = GetParam() == "sdpa_fwd" ? 50 : 20;
    const auto problems = exploreProblemSpace(metadata, request, SERVES_EVERYTHING).problems();
    ASSERT_GT(problems.size(), GetParam() == "sdpa_fwd" ? 2500U : 1200U);

    size_t wide = 0;
    size_t square = 0;
    size_t cross = 0;
    int64_t narrowest = INT64_MAX;
    std::set<std::string> layouts;
    for(const auto& point : problems)
    {
        const auto headDim = at(point, "head_dim");
        narrowest = std::min(narrowest, headDim);
        wide += headDim >= 32 ? 1 : 0;
        const auto q = at(point, "seqlen_q");
        const auto k = at(point, "seqlen_k");
        square += q == k ? 1 : 0;
        if(q > k)
        {
            ++cross;
            // A causal mask over more queries than keys is anchored top-left, where every
            // query row keeps a key.
            if(std::get<bool>(point.at("is_causal")))
            {
                EXPECT_EQ(std::get<std::string>(point.at("alignment")), "top_left")
                    << "a bottom-right causal mask with more queries than keys";
            }
        }
        layouts.insert(std::get<std::string>(point.at("layout")));
    }
    const auto share = [&problems](size_t count) {
        return static_cast<double>(count) / static_cast<double>(problems.size());
    };

    // Measured over seeds 0 to 20 no lower than 0.85 and 0.29 (sdpa_fwd, 50 points) and 0.75 and
    // 0.29 (sdpa_bwd, 20 points), so one pair of floors holds for both. The wide floor is set well
    // above the 0.57 a log-uniform head_dim from 1 would leave at most and below the measured
    // shares. The first pass spreads over about 900 combinations of a few points each, whose
    // anchored quota (the mixture's share of a combination's own count, the archetypes' D of 64
    // and 128 among it) is small, so the share is lower than the declared mixture alone would give.
    constexpr double SDPA_WIDE_SHARE = 0.7;
    constexpr double SDPA_SQUARE_SHARE = 0.1;
    EXPECT_GE(narrowest, 8) << "the declared head_dim range";
    EXPECT_GT(share(wide), SDPA_WIDE_SHARE) << "most rows should be heads of D >= 32";
    EXPECT_GT(share(square), SDPA_SQUARE_SHARE) << "prefill is the dominant case";
    EXPECT_GT(cross, 0U) << "no cross attention";
    // Every declared layout; the forward also declares batch_slice, a slice of a larger batch.
    std::set<std::string> declaredLayouts{"bhsd", "bshd", "kv_bhsd", "qkv_packed", "sbhd"};
    if(GetParam() == "sdpa_fwd")
    {
        declaredLayouts.insert("batch_slice");
    }
    EXPECT_EQ(layouts, declaredLayouts);
}

INSTANTIATE_TEST_SUITE_P(SdpaDeclarations,
                         TestShippedSdpaCorpus,
                         ::testing::Values("sdpa_fwd", "sdpa_bwd"));

} // namespace hipdnn_corpus_gen
