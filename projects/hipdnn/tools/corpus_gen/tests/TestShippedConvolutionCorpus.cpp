// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file TestShippedConvolutionCorpus.cpp
 * @brief Generates and labels whole corpora of the four shipped convolution declarations.
 *
 * Each case runs the full first pass of every convolution operation, seconds each, past the
 * quick tier's per-case budget: this binary is in the standard tier (test_categories.yaml).
 */

#include <gtest/gtest.h>

#include <hipdnn_corpus_gen/ProblemSpace.hpp>
#include <hipdnn_corpus_gen/RegimeFocus.hpp>
#include <hipdnn_corpus_gen/RegimeLabel.hpp>
#include <hipdnn_corpus_gen/WorkloadSampling.hpp>

#include "OperationsDir.hpp"
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

namespace hipdnn_corpus_gen
{
namespace
{

const ProblemOracle ACCEPT_EVERYTHING = [](const ProblemPoint&) { return true; };

int64_t at(const ProblemPoint& point, const std::string& name)
{
    const auto found = point.find(name);
    return found == point.end() ? 0 : std::get<int64_t>(found->second);
}

/// One spatial axis of a convolution: its filter extent, stride, dilation and padding.
struct ConvAxis
{
    const char* filter;
    const char* stride;
    const char* dilation;
    const char* pad;
};

constexpr std::array<ConvAxis, 3> CONV_AXES{{{"R", "stride_h", "dilation_h", "pad_h"},
                                             {"S", "stride_w", "dilation_w", "pad_w"},
                                             {"T", "stride_d", "dilation_d", "pad_d"}}};

/// The first axis of @p point outside the shipped convolution bounds, or empty: a filter up to
/// 11, stride up to 4, dilation up to 8, padding up to "same" (half the dilated reach, rounded
/// up), and a stride up to the dilated extent unless the filter is one tap wide.
std::string outsideTheBounds(const ProblemPoint& point)
{
    for(const auto& axis : CONV_AXES)
    {
        const auto filter = at(point, axis.filter);
        const auto stride = at(point, axis.stride);
        const auto dilation = at(point, axis.dilation);
        const auto pad = at(point, axis.pad);
        const auto reach = dilation * (filter - 1);
        if(filter < 1 || filter > 11 || stride < 1 || stride > 4 || dilation < 1 || dilation > 8
           || pad < 0 || 2 * pad > reach + 1 || (filter > 1 && stride > reach + 1))
        {
            return axis.filter;
        }
    }
    return {};
}

/// A first pass of @p points per unweighted combination under @p seed, with the forms that leave
/// a problem's geometry alone (mode, compute type, storage, and the fused forward's fusion and
/// activation) held at their defaults by a keep. These cases judge geometry: what is anchored,
/// how far the walk reaches, the regime a shape is filed under; rank, layout, padding and dtype
/// stay free. With every form free the walk spread over 432 combinations of each declaration
/// (1024 sampled for the fused one), 37-55 s a case.
ExplorationRequest geometricForms(const OperationMetadata& metadata, int64_t points, uint64_t seed)
{
    ExplorationRequest request;
    request.pointsPerCombination = points;
    request.seed = seed;
    const auto defaults = test::withDefaultCategoricals(metadata, {});
    for(const std::string name : {"conv_mode", "compute", "storage", "fusion", "mode"})
    {
        if(metadata.find(name) != nullptr)
        {
            request.keep.push_back({name, std::get<std::string>(defaults.at(name))});
        }
    }
    return request;
}

constexpr std::array<const char*, 4> CONVOLUTION_OPERATIONS{
    "conv_fwd", "conv_bwd_data", "conv_bwd_weights", "conv_bias_activation"};

struct SeededConvCorpus
{
    const char* operation;
    OperationMetadata metadata;
    ProblemCorpus corpus;
};

const std::vector<SeededConvCorpus>& geometricCorpora20Seed11()
{
    static const auto s_corpora = [] {
        std::vector<SeededConvCorpus> out;
        out.reserve(CONVOLUTION_OPERATIONS.size());
        for(const auto* operation : CONVOLUTION_OPERATIONS)
        {
            auto metadata = test::shippedOperation(operation);
            auto corpus = exploreProblemSpace(
                metadata, geometricForms(metadata, 20, 11), ACCEPT_EVERYTHING);
            out.push_back({operation, std::move(metadata), std::move(corpus)});
        }
        return out;
    }();
    return s_corpora;
}

} // namespace

TEST(TestShippedConvolutionCorpus, EveryPopulationIsAnchoredAndA3dProblemIsNeverThe2dOne)
{
    // A combination's archetype quota is a fifth of its first-pass count, fewer anchors than a
    // convolution declares archetypes. A round that began at the first declared archetype never
    // reached the depthwise, grouped and 3-D ones declared last (1 depthwise graph in 2000), and
    // the 2-D archetypes, whose depth is 1, filled the 3-D half of the corpus with the 2-D
    // problem in five-dimensional tensors. Every population is now anchored, and a 3-D problem
    // has a depth or a depth filter above 1.
    for(const auto& entry : geometricCorpora20Seed11())
    {
        const std::string operation = entry.operation;
        const auto& corpus = entry.corpus;

        size_t depthwise = 0;
        size_t grouped = 0;
        size_t volumetric = 0;
        for(const auto& point : corpus.anchoredPoints())
        {
            const auto groups = at(point, "groups");
            depthwise += groups > 1 && groups == at(point, "C") ? 1 : 0;
            grouped += groups > 1 && groups < at(point, "C") ? 1 : 0;
            volumetric
                += std::get<std::string>(point.at("spatial")) == "3d" && at(point, "D") > 1 ? 1 : 0;
        }
        EXPECT_GT(depthwise, 0U) << operation << " anchors no depthwise convolution";
        EXPECT_GT(grouped, 0U) << operation << " anchors no grouped convolution";
        EXPECT_GT(volumetric, 0U) << operation << " anchors no 3-D convolution over a depth";
        for(const auto& point : corpus.problems())
        {
            if(std::get<std::string>(point.at("spatial")) == "3d")
            {
                EXPECT_TRUE(at(point, "D") > 1 || at(point, "T") > 1)
                    << operation << " " << detail::describe(point);
            }
        }
    }
}

TEST(TestShippedConvolutionCorpus, ExplorationStaysInsideTheConvolutionBounds)
{
    // Unbounded, exploration drew filters a thousand wide with padding to match (4x21x1403,
    // padded 650), which implicit GEMM accepts as the catch-all engine and then runs for
    // minutes: the pilot's "hung" kernels; and padding past "same" left 82% of a swept MIOpen
    // corpus reading only padding. Anchored draws may pass the bounds (RepLKNet's 31x31 is a
    // real layer); exploration may not.
    for(const auto* operation : CONVOLUTION_OPERATIONS)
    {
        const auto metadata = test::shippedOperation(operation);
        const auto corpus
            = exploreProblemSpace(metadata, geometricForms(metadata, 40, 17), ACCEPT_EVERYTHING);

        int64_t explored = 0;
        int64_t outside = 0;
        std::string first;
        for(const auto& combination : corpus.combinations)
        {
            const auto anchored
                = static_cast<size_t>(combination.fromArchetypes + combination.fromNeighbourhood);
            for(size_t i = anchored; i < combination.problems.size(); ++i)
            {
                ++explored;
                const auto axis = outsideTheBounds(combination.problems[i]);
                if(!axis.empty())
                {
                    ++outside;
                    if(first.empty())
                    {
                        first = axis + ": " + detail::describe(combination.problems[i]);
                    }
                }
            }
        }
        EXPECT_GT(explored, 0) << operation << " explored nothing";
        EXPECT_EQ(outside, 0) << operation << ": " << outside << " of " << explored
                              << " explored problems outside the bounds, first on " << first;
    }
}

TEST(TestShippedConvolutionCorpus, EveryProblemCarriesALabelItsDeclarationSpells)
{
    // The conv pilot's coverage read one regime named "" with 0 graphs below its floor of 100,
    // and its per-regime metrics were empty: its corpora carried no label. The label each
    // problem is filed under (manifest.csv's `regime`, which uhd_gen joins onto every collected
    // row) must be one of the declared ones, across anchored and explored problems alike, or a
    // floor asks for a population no row is filed under.
    for(const auto* operation : CONVOLUTION_OPERATIONS)
    {
        const auto metadata = test::shippedOperation(operation);
        const auto declared = declaredRegimeLabels(metadata);
        const std::set<std::string> spelled(declared.begin(), declared.end());

        std::set<std::string> filed;
        for(const auto& point :
            exploreProblemSpace(metadata, geometricForms(metadata, 20, 23), ACCEPT_EVERYTHING)
                .problems())
        {
            const auto label = regimeLabel(metadata, point);
            EXPECT_EQ(spelled.count(label), 1U)
                << operation << " filed " << detail::describe(point) << " under '" << label << "'";
            filed.insert(label);
        }
        // Kernel shape, grouping and rank all vary across a convolution corpus.
        EXPECT_GE(filed.size(), 6U) << operation;
    }
}

TEST(TestShippedConvolutionCorpus, TheGroupedDepthwiseAndVolumetricPatchRegimesAreAnchored)
{
    // A MIOpen-vs-hipkernel bake-off missed the faster engine on grouped, depthwise and 3-D
    // graphs about twice as often as on dense 2-D ones. The engine models had been trained on
    // corpora whose generated draws were about 80% dense: four fifths of a combination's draws
    // follow the archetypes, and no declaration anchored a grouped 3-D or a patch 3-D layer (the
    // forward and weight-gradient ones only two grouped 2-D layers), while fixed-group channel
    // perturbation starved grouped and depthwise anchors in the neighbourhood phase. Every one of
    // these populations must be drawn from real layers, in every direction, and carry their share
    // through the neighbourhood.
    size_t allAnchoredTotal = 0;
    size_t allAnchoredNonDense = 0;
    size_t allNearbyTotal = 0;
    size_t allNearbyNonDense = 0;
    for(const auto& entry : geometricCorpora20Seed11())
    {
        const auto& operation = entry.operation;
        const auto& metadata = entry.metadata;
        const auto& corpus = entry.corpus;

        std::set<std::string> anchored;
        size_t anchoredTotal = 0;
        size_t anchoredNonDense = 0;
        for(const auto& point : corpus.anchoredPoints())
        {
            anchored.insert(regimeLabel(metadata, point));
            ++anchoredTotal;
            anchoredNonDense += at(point, "groups") > 1 ? 1U : 0U;
        }
        for(const std::string regime : {"pointwise_grouped_2d",
                                        "pointwise_grouped_3d",
                                        "small_grouped_2d",
                                        "small_depthwise_2d",
                                        "large_depthwise_2d",
                                        "small_grouped_3d",
                                        "small_depthwise_3d",
                                        "patch_dense_3d"})
        {
            EXPECT_EQ(anchored.count(regime), 1U) << operation << " anchors nothing in " << regime;
        }

        // Per combination, the neighbourhood phase must deliver its fair share of non-dense
        // neighbours proportional to the non-dense anchors drawn (not starve them when dense
        // anchors have a higher acceptance rate).
        size_t nearbyTotal = 0;
        size_t nearbyNonDense = 0;
        double expectedNearbyNonDense = 0.0;
        for(const auto& combination : corpus.combinations)
        {
            const auto anchorCount = static_cast<size_t>(combination.fromArchetypes);
            const auto nearbyCount = static_cast<size_t>(combination.fromNeighbourhood);
            size_t combNonDenseAnchors = 0;
            for(size_t i = 0; i < anchorCount && i < combination.problems.size(); ++i)
            {
                combNonDenseAnchors += at(combination.problems[i], "groups") > 1 ? 1U : 0U;
            }
            if(anchorCount > 0)
            {
                expectedNearbyNonDense += static_cast<double>(nearbyCount)
                                          * static_cast<double>(combNonDenseAnchors)
                                          / static_cast<double>(anchorCount);
            }
            const auto end = anchorCount + nearbyCount;
            for(size_t i = anchorCount; i < end && i < combination.problems.size(); ++i)
            {
                ++nearbyTotal;
                nearbyNonDense += at(combination.problems[i], "groups") > 1 ? 1U : 0U;
            }
        }
        ASSERT_GT(anchoredTotal, 0U) << operation;
        ASSERT_GT(nearbyTotal, 0U) << operation;
        EXPECT_GE(static_cast<double>(nearbyNonDense), 0.80 * expectedNearbyNonDense)
            << operation << " neighbourhood starved non-dense anchors (" << nearbyNonDense
            << " actual vs " << expectedNearbyNonDense << " fair-share expected)";
        allAnchoredTotal += anchoredTotal;
        allAnchoredNonDense += anchoredNonDense;
        allNearbyTotal += nearbyTotal;
        allNearbyNonDense += nearbyNonDense;
        // Deleting the added 2-D grouped, depthwise and patch archetypes must fail: count distinct
        // admitted archetypes per actual admitted problem's regime via combination.archetypeOf.
        std::map<std::string, std::set<size_t>> admittedByRegime;
        for(const auto& combination : corpus.combinations)
        {
            for(size_t j = 0; j < combination.archetypeOf.size() && j < combination.problems.size();
                ++j)
            {
                admittedByRegime[regimeLabel(metadata, combination.problems[j])].insert(
                    combination.archetypeOf[j]);
            }
        }
        EXPECT_GE(admittedByRegime["small_grouped_2d"].size(), 6U) << operation;
        EXPECT_GE(admittedByRegime["small_depthwise_2d"].size(), 3U) << operation;
        EXPECT_GE(admittedByRegime["large_depthwise_2d"].size(), 4U) << operation;
        EXPECT_GE(admittedByRegime["patch_dense_2d"].size(), 5U) << operation;
    }
    EXPECT_GE(static_cast<double>(allAnchoredNonDense) / static_cast<double>(allAnchoredTotal),
              0.22)
        << "convolution anchored non-dense share fell back toward the old dense skew ("
        << allAnchoredNonDense << "/" << allAnchoredTotal << ")";
    EXPECT_GE(static_cast<double>(allNearbyNonDense) / static_cast<double>(allNearbyTotal), 0.20)
        << "convolution neighbourhood non-dense share fell back toward the old dense skew ("
        << allNearbyNonDense << "/" << allNearbyTotal << ")";
}

TEST(TestShippedConvolutionCorpus, NeighbourhoodPreservesDenseGroupedAndDepthwiseRegimes)
{
    // Directly exercise the four shipped convolution declarations (reusing the cached parsed
    // metadata) so removing align_to, keep_above_align, tie_when_equal, or the conditional groups
    // mirror from any shipped JSON fails immediately.
    std::mt19937_64 rng(23);
    for(const auto& entry : geometricCorpora20Seed11())
    {
        const auto& operation = entry.operation;
        const auto& metadata = entry.metadata;

        const ProblemPoint dense{{"N", int64_t{4}},
                                 {"C", int64_t{64}},
                                 {"K", int64_t{64}},
                                 {"groups", int64_t{1}},
                                 {"H", int64_t{28}},
                                 {"W", int64_t{28}}};
        for(int i = 0; i < 60; ++i)
        {
            const auto moved = detail::perturbWithinNeighbourhood(metadata, dense, rng);
            EXPECT_EQ(at(moved, "groups"), 1) << operation;
            EXPECT_EQ(at(moved, "C") % 8, 0) << operation;
            EXPECT_EQ(at(moved, "K") % 8, 0) << operation;
        }

        for(const auto& [anchorC, anchorK, anchorG] :
            std::vector<std::tuple<int64_t, int64_t, int64_t>>{{128, 128, 32}, {240, 240, 10}})
        {
            const ProblemPoint grouped{{"N", int64_t{4}},
                                       {"C", anchorC},
                                       {"K", anchorK},
                                       {"groups", anchorG},
                                       {"H", int64_t{28}},
                                       {"W", int64_t{28}}};
            for(int i = 0; i < 120; ++i)
            {
                const auto moved = detail::perturbWithinNeighbourhood(metadata, grouped, rng);
                const auto c = at(moved, "C");
                const auto k = at(moved, "K");
                const auto g = at(moved, "groups");
                EXPECT_EQ(g, anchorG) << operation;
                EXPECT_GT(c, g) << operation << " grouped anchor collapsed into depthwise";
                EXPECT_EQ(c % g, 0) << operation;
                EXPECT_EQ(k % g, 0) << operation;
            }
        }

        for(const int64_t width : {int64_t{16}, int64_t{96}})
        {
            const ProblemPoint depthwise{{"N", int64_t{4}},
                                         {"C", width},
                                         {"K", width},
                                         {"groups", width},
                                         {"H", int64_t{28}},
                                         {"W", int64_t{28}}};
            std::set<int64_t> seen;
            for(int i = 0; i < 120; ++i)
            {
                const auto moved = detail::perturbWithinNeighbourhood(metadata, depthwise, rng);
                const auto c = at(moved, "C");
                const auto k = at(moved, "K");
                const auto g = at(moved, "groups");
                EXPECT_EQ(c % 8, 0) << operation;
                EXPECT_LE(std::abs(c - width), 32) << operation;
                EXPECT_EQ(g, c) << operation << " depthwise groups drifted from C";
                EXPECT_EQ(k, c) << operation << " depthwise K drifted from C";
                seen.insert(c);
            }
            EXPECT_EQ(seen.count(width - 8), 1U) << operation;
            EXPECT_EQ(seen.count(width + 8), 1U) << operation;
        }
    }
}

} // namespace hipdnn_corpus_gen
