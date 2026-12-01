// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file TestCorpusRealism.cpp
 * @brief Measures what fraction of a generated corpus could come from a real workload.
 *
 * Validity is tested elsewhere; this checks realism. The predicate is written from real
 * networks, independent of the declared archetypes, so a drifting declaration cannot move it.
 */

#include <gtest/gtest.h>

#include <hipdnn_corpus_gen/ProblemSpace.hpp>
#include <hipdnn_corpus_gen/WorkloadSampling.hpp>

#include <nlohmann/json.hpp>

#include "OperationsDir.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <string>

namespace hipdnn_corpus_gen
{
namespace
{

int64_t at(const ProblemPoint& point, const std::string& name)
{
    const auto found = point.find(name);
    return found == point.end() ? 0 : std::get<int64_t>(found->second);
}

/// Whether a convolution looks like one a network contains.
///
/// Square or common-aspect image (or a 1-D sequence: the 2-D convolution one row high),
/// channels aligned to 8 (or a mono or 3-channel input), a filter size real networks use,
/// square or one side of a factorised 1xn/nx1, and padding no larger than "same".
bool looksLikeALayer(const ProblemPoint& point)
{
    const auto n = at(point, "N");
    const auto c = at(point, "C");
    const auto k = at(point, "K");
    const auto h = at(point, "H");
    const auto w = at(point, "W");
    const auto r = at(point, "R");
    const auto s = at(point, "S");
    const auto pad = at(point, "pad_h");
    const auto stride = at(point, "stride_h");
    const auto dilation = at(point, "dilation_h");

    if(n <= 0 || c <= 0 || k <= 0 || h <= 0 || w <= 0 || r <= 0 || s <= 0)
    {
        return false;
    }

    // Speech and audio (Conformer, wav2vec 2.0, Whisper): any length, no height.
    const bool sequence = h == 1 && r == 1 && pad == 0;
    const auto aspect = static_cast<double>(w) / static_cast<double>(h);
    const bool plausibleShape = sequence || aspect == 1.0 || std::abs(aspect - 4.0 / 3.0) < 0.02
                                || std::abs(aspect - 2.0) < 0.02;

    const bool plausibleChannels = (c == 1 || c == 3 || c % 8 == 0) && k % 8 == 0;

    // Even sizes too: 2x2/stride 2 reductions and the 4x4/stride 4 ConvNeXt stem. 10 is
    // wav2vec 2.0's waveform stem, 14 and 16 the patch projections, 31 RepLKNet's depthwise and
    // the Conformer's.
    const std::set<int64_t> filters{1, 2, 3, 4, 5, 7, 10, 11, 14, 16, 31};
    // Square, or one side of a factorised filter (Inception-v3's 1x7 and 7x1).
    const bool plausibleFilter
        = filters.count(r) == 1 && filters.count(s) == 1 && (r == s || r == 1 || s == 1);

    // Real networks pad anywhere from 0 to "same" (AlexNet's 11x11 uses pad 2), never beyond
    // what the filter reaches.
    const bool plausiblePadding = pad >= 0 && pad <= (dilation * (r - 1)) / 2;

    const std::set<int64_t> strides{1, 2, 4, 14, 16};

    return plausibleShape && plausibleChannels && plausibleFilter && plausiblePadding
           && strides.count(stride) == 1;
}

OperationMetadata shippedConvolution()
{
    std::ifstream file(hipdnn_corpus_gen::test::operationsDir() + "/conv_fwd.opmeta.json");
    EXPECT_TRUE(file.good());
    auto load = parseOperationMetadata(nlohmann::json::parse(file));
    EXPECT_TRUE(load.ok()) << (load.errors.empty() ? "" : load.errors.front());
    return load.metadata.value_or(OperationMetadata{});
}

const ProblemOracle ACCEPT_EVERYTHING = [](const ProblemPoint&) { return true; };

struct Composition
{
    double realistic = 0.0;
    size_t total = 0;
    int64_t fromArchetypes = 0;
    int64_t fromNeighbourhood = 0;
    int64_t fromExploration = 0;
};

Composition compose(const ProblemCorpus& corpus)
{
    Composition composition;
    size_t realistic = 0;
    for(const auto& point : corpus.problems())
    {
        realistic += looksLikeALayer(point) ? 1 : 0;
    }
    for(const auto& combination : corpus.combinations)
    {
        composition.fromArchetypes += combination.fromArchetypes;
        composition.fromNeighbourhood += combination.fromNeighbourhood;
        composition.fromExploration += combination.fromExploration;
    }
    composition.total = corpus.problems().size();
    composition.realistic = composition.total == 0 ? 0.0
                                                   : static_cast<double>(realistic)
                                                         / static_cast<double>(composition.total);
    return composition;
}

} // namespace

TEST(TestCorpusRealism, MostOfTheShippedConvolutionCorpusLooksLikeRealLayers)
{
    ExplorationRequest request;
    request.pointsPerCombination = 300;
    request.seed = 11;

    const auto composition
        = compose(exploreProblemSpace(shippedConvolution(), request, ACCEPT_EVERYTHING));

    ASSERT_GT(composition.total, 0U);
    // Logged so the actual realism figure is visible, not just pass/fail.
    GTEST_LOG_(INFO) << composition.total << " shapes, " << (composition.realistic * 100.0)
                     << "% realistic; " << composition.fromArchetypes << " archetype, "
                     << composition.fromNeighbourhood << " neighbourhood, "
                     << composition.fromExploration << " exploration";
    EXPECT_GT(composition.realistic, 0.5)
        << "only " << (composition.realistic * 100.0) << "% of " << composition.total
        << " shapes resemble a layer; the uniform search this replaces managed 0.04%";
}

TEST(TestCorpusRealism, EveryConvolutionPopulationIsAnchoredAndA3dProblemIsNeverThe2dOne)
{
    // A combination's archetype quota is a fifth of its first-pass count, fewer anchors than a
    // convolution declares archetypes. A round that began at the first declared archetype never
    // reached the depthwise, grouped and 3-D ones declared last (1 depthwise graph in 2000), and
    // the 2-D archetypes, whose depth is 1, filled the 3-D half of the corpus with the 2-D
    // problem in five-dimensional tensors. Every population is now anchored, and a 3-D problem
    // has a depth or a depth filter above 1.
    for(const std::string operation :
        {"conv_fwd", "conv_bwd_data", "conv_bwd_weights", "conv_bias_activation"})
    {
        ExplorationRequest request;
        request.pointsPerCombination = 20;
        request.seed = 11;
        const auto corpus
            = exploreProblemSpace(test::shippedOperation(operation), request, ACCEPT_EVERYTHING);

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

TEST(TestCorpusRealism, TheCorpusStillContainsShapesNobodyDeclared)
{
    // A corpus of only anchors teaches only the anchors; §5.4 keeps an exploration share.
    ExplorationRequest request;
    request.pointsPerCombination = 300;
    request.seed = 12;

    const auto composition
        = compose(exploreProblemSpace(shippedConvolution(), request, ACCEPT_EVERYTHING));

    EXPECT_LT(composition.realistic, 0.98)
        << "the corpus is entirely anchored and covers nothing unexpected";
    EXPECT_GT(composition.fromExploration, 0);
}

TEST(TestCorpusRealism, GrowingTowardACountKeepsTheDeclaredMixture)
{
    // --count grows every served combination past its first-pass target. Growth that only
    // searched would make a corpus of 25,000 per operation almost entirely exploration,
    // however the first pass was mixed; --anchor-scaling sizes the declared mixture's share
    // to the corpus target instead.
    ExplorationRequest request;
    request.pointsPerCombination = 20;
    request.corpusTarget = 4000;
    request.seed = 16;
    request.anchorScaling = true;

    const auto composition
        = compose(exploreProblemSpace(shippedConvolution(), request, ACCEPT_EVERYTHING));

    ASSERT_GE(composition.total, 4000U);
    const auto anchored
        = static_cast<double>(composition.fromArchetypes + composition.fromNeighbourhood)
          / static_cast<double>(composition.total);
    GTEST_LOG_(INFO) << composition.total << " shapes, " << (composition.realistic * 100.0)
                     << "% realistic, " << (anchored * 100.0) << "% anchored";
    // The declaration asks for 80% anchored; draws a combination cannot admit fall to the search.
    EXPECT_GT(anchored, 0.6) << "growth ignored the declared mixture";
    EXPECT_GT(composition.realistic, 0.5);
    EXPECT_GT(composition.fromExploration, 0) << "growth dropped the exploration floor";
}

TEST(TestCorpusRealism, NoConvolutionArchetypeIsDrawnAtTheOtherSpatialRank)
{
    // A recorded 2-D layer offered as a 3-D convolution of depth 1 is a shape no network runs.
    for(const auto& file :
        std::filesystem::directory_iterator(hipdnn_corpus_gen::test::operationsDir()))
    {
        const auto name = file.path().filename().string();
        if(name.rfind("conv", 0) != 0 || name.find(".opmeta.json") == std::string::npos)
        {
            continue;
        }
        std::ifstream stream(file.path());
        const auto parsed = parseOperationMetadata(nlohmann::json::parse(stream));
        ASSERT_TRUE(parsed.ok()) << name;

        ExplorationRequest request;
        request.pointsPerCombination = 60;
        request.seed = 22;
        const auto corpus = exploreProblemSpace(*parsed.metadata, request, ACCEPT_EVERYTHING);
        int64_t anchored3d = 0;
        for(const auto& combination : corpus.combinations)
        {
            const auto count
                = static_cast<size_t>(combination.fromArchetypes + combination.fromNeighbourhood);
            for(size_t i = 0; i < count && i < combination.problems.size(); ++i)
            {
                const auto& point = combination.problems[i];
                if(std::get<std::string>(point.at("spatial")) != "3d")
                {
                    continue;
                }
                ++anchored3d;
                EXPECT_FALSE(at(point, "D") == 1 && at(point, "T") == 1)
                    << name << ": " << detail::describe(point);
            }
        }
        EXPECT_GT(anchored3d, 0) << name << " drew no 3-D workload";
    }
}

TEST(TestCorpusRealism, EverySourceContributes)
{
    // Any source silently dropping to zero would leave the row count unchanged.
    ExplorationRequest request;
    request.pointsPerCombination = 200;
    request.seed = 13;

    const auto composition
        = compose(exploreProblemSpace(shippedConvolution(), request, ACCEPT_EVERYTHING));

    EXPECT_GT(composition.fromArchetypes, 0);
    EXPECT_GT(composition.fromNeighbourhood, 0);
    EXPECT_GT(composition.fromExploration, 0);
}

TEST(TestCorpusRealism, TheAnchoredShapesAreTheRealisticOnes)
{
    // Ensures the realism comes from the archetype and neighbourhood draws, not luck.
    const auto metadata = shippedConvolution();
    ExplorationRequest request;
    request.pointsPerCombination = 200;
    request.seed = 14;

    const auto corpus = exploreProblemSpace(metadata, request, ACCEPT_EVERYTHING);

    for(const auto& combination : corpus.combinations)
    {
        const auto anchored
            = static_cast<size_t>(combination.fromArchetypes + combination.fromNeighbourhood);
        size_t realistic = 0;
        for(size_t i = 0; i < anchored && i < combination.problems.size(); ++i)
        {
            realistic += looksLikeALayer(combination.problems[i]) ? 1 : 0;
        }
        if(anchored == 0)
        {
            continue;
        }
        EXPECT_GT(static_cast<double>(realistic) / static_cast<double>(anchored), 0.9)
            << detail::describe(combination.categorical) << ": anchored draws are not realistic";
    }
}

TEST(TestCorpusRealism, TheCorpusIsNotJustTheArchetypesRepeated)
{
    // Realism alone could be met by repeating a few archetypes.
    ExplorationRequest request;
    request.pointsPerCombination = 300;
    request.seed = 15;

    const auto corpus = exploreProblemSpace(shippedConvolution(), request, ACCEPT_EVERYTHING);

    std::set<std::string> distinct;
    for(const auto& point : corpus.problems())
    {
        distinct.insert(detail::describe(point));
    }
    EXPECT_EQ(distinct.size(), corpus.problems().size()) << "the corpus repeats itself";
    EXPECT_GT(distinct.size(), 500U);
}

TEST(TestCorpusRealism, TheAnchoredGeometriesCoverStridePaddingAndDilation)
{
    // Measured over anchored draws only: exploration varies these axes freely and would pass
    // without any realistic strided or dilated layer.
    ExplorationRequest request;
    request.pointsPerCombination = 400;
    request.seed = 31;

    const auto corpus = exploreProblemSpace(shippedConvolution(), request, ACCEPT_EVERYTHING);

    std::set<int64_t> strides;
    std::set<int64_t> paddings;
    std::set<int64_t> dilations;
    std::set<int64_t> filters;
    for(const auto& combination : corpus.combinations)
    {
        const auto anchored
            = static_cast<size_t>(combination.fromArchetypes + combination.fromNeighbourhood);
        for(size_t i = 0; i < anchored && i < combination.problems.size(); ++i)
        {
            strides.insert(at(combination.problems[i], "stride_h"));
            paddings.insert(at(combination.problems[i], "pad_h"));
            dilations.insert(at(combination.problems[i], "dilation_h"));
            filters.insert(at(combination.problems[i], "R"));
        }
    }

    const auto covers = [](const std::set<int64_t>& seen, const std::set<int64_t>& wanted) {
        std::set<int64_t> missing;
        for(const auto value : wanted)
        {
            if(seen.count(value) == 0)
            {
                missing.insert(value);
            }
        }
        return missing;
    };

    EXPECT_TRUE(covers(strides, {1, 2, 4, 16}).empty()) << "strides not covered by any archetype";
    EXPECT_TRUE(covers(paddings, {0, 1, 2, 3, 4}).empty()) << "paddings not covered";
    EXPECT_TRUE(covers(dilations, {1, 2, 3, 4}).empty()) << "dilations not covered";
    EXPECT_TRUE(covers(filters, {1, 2, 3, 4, 5, 7, 11, 16}).empty()) << "filter sizes not covered";

    // Not just one draw per value.
    int64_t strided = 0;
    int64_t dilated = 0;
    int64_t padded = 0;
    for(const auto& point : corpus.problems())
    {
        strided += at(point, "stride_h") > 1 ? 1 : 0;
        dilated += at(point, "dilation_h") > 1 ? 1 : 0;
        padded += at(point, "pad_h") > 0 ? 1 : 0;
    }
    const auto total = static_cast<double>(corpus.problems().size());
    GTEST_LOG_(INFO) << "declared space: " << (100.0 * static_cast<double>(strided) / total)
                     << "% strided, " << (100.0 * static_cast<double>(dilated) / total)
                     << "% dilated, " << (100.0 * static_cast<double>(padded) / total)
                     << "% padded, over " << strides.size() << " strides, " << paddings.size()
                     << " paddings, " << dilations.size() << " dilations";
    EXPECT_GT(static_cast<double>(strided) / total, 0.05)
        << "strided convolutions are a rounding error";
    EXPECT_GT(static_cast<double>(dilated) / total, 0.02)
        << "dilated convolutions are a rounding error";
    EXPECT_GT(static_cast<double>(padded) / total, 0.20)
        << "padded convolutions are a rounding error";
}

TEST(TestCorpusRealism, EveryDeclaredArchetypeSetIsActuallyDrawnFrom)
{
    // A declaration whose archetypes never match a combination still parses and validates.
    for(const auto& file :
        std::filesystem::directory_iterator(hipdnn_corpus_gen::test::operationsDir()))
    {
        if(file.path().string().find(".opmeta.json") == std::string::npos)
        {
            continue;
        }
        std::ifstream stream(file.path());
        ASSERT_TRUE(stream.good()) << file.path();
        const auto parsed = parseOperationMetadata(nlohmann::json::parse(stream));
        ASSERT_TRUE(parsed.ok()) << file.path().filename() << ": "
                                 << (parsed.errors.empty() ? "" : parsed.errors.front());
        if(parsed.metadata->archetypes.empty())
        {
            continue;
        }

        // Each assertion is about whether a source contributes at all, not how much: 20 points a
        // combination still draws from the archetypes (38 and up) and their neighbourhood (108 and
        // up) of every shipped declaration at this seed, at a third of the 60-point cost.
        ExplorationRequest request;
        request.pointsPerCombination = 20;
        request.seed = 21;

        const auto composition
            = compose(exploreProblemSpace(*parsed.metadata, request, ACCEPT_EVERYTHING));
        EXPECT_GT(composition.fromArchetypes, 0)
            << parsed.metadata->operation << " declares " << parsed.metadata->archetypes.size()
            << " archetypes and drew from none of them";
        EXPECT_GT(composition.fromNeighbourhood, 0)
            << parsed.metadata->operation << " never perturbed an anchor";
    }
}

namespace
{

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

} // namespace

TEST(TestCorpusRealism, ExplorationStaysInsideTheConvolutionBounds)
{
    // Unbounded, exploration drew filters a thousand wide with padding to match (4x21x1403,
    // padded 650), which implicit GEMM accepts as the catch-all engine and then runs for
    // minutes: the pilot's "hung" kernels; and padding past "same" left 82% of a swept MIOpen
    // corpus reading only padding. Anchored draws may pass the bounds (RepLKNet's 31x31 is a
    // real layer); exploration may not.
    for(const std::string operation :
        {"conv_fwd", "conv_bwd_data", "conv_bwd_weights", "conv_bias_activation"})
    {
        ExplorationRequest request;
        request.pointsPerCombination = 40;
        request.seed = 17;
        const auto corpus
            = exploreProblemSpace(test::shippedOperation(operation), request, ACCEPT_EVERYTHING);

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

TEST(TestCorpusRealism, EveryConvolutionArchetypeSatisfiesTheDeclaredConstraints)
{
    // The archetypes are real layers, so a constraint that refuses one is the constraint's
    // error: the plausibility bounds on padding and stride must leave every one admissible at
    // its own rank.
    for(const std::string operation :
        {"conv_fwd", "conv_bwd_data", "conv_bwd_weights", "conv_bias_activation"})
    {
        const auto metadata = test::shippedOperation(operation);
        ASSERT_FALSE(metadata.archetypes.empty()) << operation;
        for(const auto& archetype : metadata.archetypes)
        {
            bool admittedAtSomeRank = false;
            std::string refused;
            for(const std::string spatial : {"2d", "3d"})
            {
                const auto categorical
                    = test::withDefaultCategoricals(metadata, ProblemPoint{{"spatial", spatial}});
                std::mt19937_64 rng(5);
                bool every = true;
                for(int draw = 0; draw < 64 && every; ++draw)
                {
                    const auto point
                        = detail::drawFromArchetype(metadata, archetype, categorical, rng);
                    if(!point.has_value() || !detail::satisfiesConstraints(metadata, *point))
                    {
                        every = false;
                        if(point.has_value() && refused.empty())
                        {
                            refused = detail::describe(*point);
                        }
                    }
                }
                admittedAtSomeRank = admittedAtSomeRank || every;
            }
            EXPECT_TRUE(admittedAtSomeRank)
                << operation << " " << archetype.name << " is refused, e.g. " << refused;
        }
    }
}

TEST(TestCorpusRealism, EveryShippedMirrorKeepsItsArchetypesProportion)
{
    // A neighbour of an archetype is near it: a mirrored extent keeps the archetype's own
    // proportion to what it follows (within the declared ratios), so a decode shape stays a
    // decode shape and a D2=1 activation keeps its row length.
    for(const auto& file :
        std::filesystem::directory_iterator(hipdnn_corpus_gen::test::operationsDir()))
    {
        if(file.path().string().find(".opmeta.json") == std::string::npos)
        {
            continue;
        }
        std::ifstream stream(file.path());
        ASSERT_TRUE(stream.good()) << file.path();
        const auto parsed = parseOperationMetadata(nlohmann::json::parse(stream));
        ASSERT_TRUE(parsed.ok()) << file.path().filename();
        const auto& metadata = *parsed.metadata;

        std::mt19937_64 rng(31);
        size_t total = 0;
        const auto combinations
            = detail::categoricalCombinations(metadata.parameters, 64, 0, total);
        for(const auto& archetype : metadata.archetypes)
        {
            for(const auto& combination : combinations)
            {
                const auto anchor
                    = detail::drawFromArchetype(metadata, archetype, combination, rng);
                if(!anchor.has_value())
                {
                    continue;
                }
                const auto moved = detail::perturbWithinNeighbourhood(metadata, *anchor, rng);
                for(const auto& [follower, hood] : metadata.neighbourhood)
                {
                    if(hood.kind != Neighbourhood::Kind::MIRROR)
                    {
                        continue;
                    }
                    const auto* parameter = metadata.find(follower);
                    const auto anchorFollower = detail::integerAt(*anchor, follower);
                    const auto anchorFollowed = detail::integerAt(*anchor, hood.mirrors);
                    const auto movedFollower = detail::integerAt(moved, follower);
                    const auto movedFollowed = detail::integerAt(moved, hood.mirrors);
                    if(parameter == nullptr || !anchorFollower || !anchorFollowed || !movedFollower
                       || !movedFollowed || *anchorFollowed <= 0 || *movedFollowed <= 0)
                    {
                        continue;
                    }
                    // A value held at its declared bound has lost its proportion by design.
                    if(*movedFollower == detail::clampToRange(*parameter, INT64_MIN)
                       || *movedFollower == detail::clampToRange(*parameter, INT64_MAX))
                    {
                        continue;
                    }
                    const auto proportion = static_cast<double>(*anchorFollower)
                                            / static_cast<double>(*anchorFollowed);
                    const auto [low, high]
                        = hood.ratios.empty()
                              ? std::pair{1.0, 1.0}
                              : std::pair{
                                    *std::min_element(hood.ratios.begin(), hood.ratios.end()),
                                    *std::max_element(hood.ratios.begin(), hood.ratios.end())};
                    const auto actual
                        = static_cast<double>(*movedFollower) / static_cast<double>(*movedFollowed);
                    // Rounding to integers moves a small extent by up to half a unit.
                    const auto slack = 1.0 + 1.0 / static_cast<double>(*movedFollowed);
                    EXPECT_GE(actual * slack, proportion * low)
                        << metadata.operation << " archetype " << archetype.name << ": " << follower
                        << "=" << *movedFollower << " vs " << hood.mirrors << "=" << *movedFollowed
                        << " lost the archetype's " << proportion << ":1";
                    EXPECT_LE(actual, proportion * high * slack)
                        << metadata.operation << " archetype " << archetype.name << ": " << follower
                        << "=" << *movedFollower << " vs " << hood.mirrors << "=" << *movedFollowed;
                }
            }
        }
    }
}

/// The shipped attention declarations: the forward, and the backward whose problem space is
/// the same one without the softmax statistics and the sink form.
class TestShippedSdpaRealism : public ::testing::TestWithParam<std::string>
{
};

TEST_P(TestShippedSdpaRealism, CorpusCoversHeadDimsLayoutsAndSequenceRelationsAModelUses)
{
    // The corpus must hold real heads (a head_dim drawn log-uniformly from 1 puts 43% of rows at
    // D <= 16, none of them a real head), every declared layout, and cross attention
    // (seqlen_q > seqlen_k).
    const auto metadata = test::shippedOperation(GetParam());

    // The first pass draws a number of points for each live combination of the unweighted
    // parameters (is_causal, alignment, form, and dtype in the backward and generate_stats in the
    // forward). The forward weights dtype, which splits the budget where an unweighted one
    // multiplies it, so the default 50 points give it about 3100 rows; the backward's 20 give
    // about 1600. Both hold the shares below over seeds 0 to 20 (measured floors in the comment
    // there) at a fraction of the cost of a larger first pass.
    ExplorationRequest request;
    request.seed = 9;
    request.pointsPerCombination = GetParam() == "sdpa_fwd" ? 50 : 20;
    const auto problems = exploreProblemSpace(metadata, request, ACCEPT_EVERYTHING).problems();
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

    // Measured over seeds 0 to 20 no lower than 0.84 and 0.28 (sdpa_fwd, 50 points) and 0.77 and
    // 0.27 (sdpa_bwd, 20 points), so one pair of floors holds for both. The wide floor is set well
    // above the 0.57 a log-uniform head_dim from 1 would leave at most and below the measured
    // shares. The first pass spreads over about 180 combinations of a few points each, whose
    // anchored quota (the mixture's share of a combination's own count, the archetypes' D of 64
    // and 128 among it) is small, so the share is lower than the declared mixture alone would give.
    constexpr double SDPA_WIDE_SHARE = 0.7;
    constexpr double SDPA_SQUARE_SHARE = 0.1;
    EXPECT_GE(narrowest, 8) << "the declared head_dim range";
    EXPECT_GT(share(wide), SDPA_WIDE_SHARE) << "most rows should be heads of D >= 32";
    EXPECT_GT(share(square), SDPA_SQUARE_SHARE) << "prefill is the dominant case";
    EXPECT_GT(cross, 0U) << "no cross attention";
    EXPECT_EQ(layouts, (std::set<std::string>{"bhsd", "bshd", "kv_bhsd", "qkv_packed", "sbhd"}));
}

TEST_P(TestShippedSdpaRealism, ArchetypesAnchorCrossAttentionAndTheHeadWidthsOfRealModels)
{
    // The anchors are what a large corpus is mostly made of, so they must themselves hold the
    // cross-attention (causal too: exploration alone reached it in 2 of 2000 forward graphs), the
    // head widths the model-pinned archetypes (D of 64 and 128) lack, and every MLA pair the
    // declaration admits: with none anchored, the MLA rows took whatever width the search drew.
    const auto metadata = test::shippedOperation(GetParam());
    const std::set<int64_t> mlaWidths
        = GetParam() == "sdpa_fwd" ? std::set<int64_t>{192, 576} : std::set<int64_t>{192};

    std::mt19937_64 rng(11);
    std::set<int64_t> headDims;
    std::set<int64_t> mlaAnchored;
    size_t cross = 0;
    size_t causalCross = 0;
    for(const bool causal : {true, false})
    {
        for(const std::string valueHead : {"same", "mla"})
        {
            const auto categorical
                = test::withDefaultCategoricals(metadata,
                                                ProblemPoint{{"dtype", std::string("bf16")},
                                                             {"is_causal", causal},
                                                             {"value_head_dim", valueHead}});
            for(const auto& archetype : metadata.archetypes)
            {
                // Enough that each of head_dim_sweep's eleven widths is drawn under either mask.
                for(int i = 0; i < 100; ++i)
                {
                    const auto drawn
                        = detail::drawFromArchetype(metadata, archetype, categorical, rng);
                    if(!drawn.has_value())
                    {
                        continue; // the archetype fixes the other mask or value width
                    }
                    const bool admitted = detail::satisfiesConstraints(metadata, *drawn);
                    if(valueHead == "mla")
                    {
                        // Every archetype is tried for an MLA combination; those that are not
                        // an MLA model draw widths the declaration refuses, which are dropped.
                        if(admitted)
                        {
                            EXPECT_EQ(mlaWidths.count(at(*drawn, "head_dim")), 1U)
                                << archetype.name << " anchors MLA at head_dim "
                                << at(*drawn, "head_dim");
                            mlaAnchored.insert(at(*drawn, "head_dim"));
                        }
                        continue;
                    }
                    EXPECT_TRUE(admitted)
                        << archetype.name
                        << " draws a point the declaration's own constraints refuse";
                    headDims.insert(at(*drawn, "head_dim"));
                    const bool isCross = at(*drawn, "seqlen_q") > at(*drawn, "seqlen_k");
                    cross += isCross ? 1 : 0;
                    causalCross += isCross && causal ? 1 : 0;
                }
            }
        }
    }
    EXPECT_GT(cross, 0U) << "no archetype anchors cross attention";
    EXPECT_GT(causalCross, 0U) << "no archetype anchors causal cross attention";
    for(const int64_t width : {40, 48, 80, 96, 112, 160, 192, 256})
    {
        EXPECT_EQ(headDims.count(width), 1U) << "no archetype anchors head_dim " << width;
    }
    EXPECT_EQ(mlaAnchored, mlaWidths) << "an MLA pair no archetype anchors";
}

INSTANTIATE_TEST_SUITE_P(SdpaDeclarations,
                         TestShippedSdpaRealism,
                         ::testing::Values("sdpa_fwd", "sdpa_bwd"));

} // namespace hipdnn_corpus_gen
