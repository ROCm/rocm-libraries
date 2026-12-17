// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file TestWorkloadSampling.cpp
 * @brief Covers drawing from archetypes and moving within neighbourhoods.
 *
 * Draws must stay plausible: every value comes from the archetype's lists, `$q.<other>` copies
 * hold, and perturbation moves each parameter the way it moves in real networks.
 */

#include <gtest/gtest.h>

#include <hipdnn_corpus_gen/WorkloadSampling.hpp>

#include <nlohmann/json.hpp>

#include "OperationsDir.hpp"
#include <cmath>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace hipdnn_corpus_gen
{
namespace
{

OperationMetadata metadataFor(const std::string& json)
{
    auto load = parseOperationMetadata(nlohmann::json::parse(json));
    EXPECT_TRUE(load.ok()) << (load.errors.empty() ? "" : load.errors.front());
    return load.metadata.value_or(OperationMetadata{});
}

void expectError(const std::string& json, const std::string& fragment)
{
    const auto load = parseOperationMetadata(nlohmann::json::parse(json));
    EXPECT_FALSE(load.ok());
    bool found = false;
    for(const auto& error : load.errors)
    {
        found = found || error.find(fragment) != std::string::npos;
    }
    EXPECT_TRUE(found) << "expected an error mentioning '" << fragment << "'";
}

/// A cut-down convolution: two correlated extents, a mirror, and a categorical the archetypes
/// disagree about.
OperationMetadata tinyConv()
{
    return metadataFor(R"({
      "schema_version": "1.1",
      "operation": "tiny_conv",
      "parameters": {
        "C":     { "type": "int64" },
        "H":     { "type": "int64" },
        "W":     { "type": "int64" },
        "R":     { "type": "int64" },
        "pad":   { "type": "int64", "range": [0, null] },
        "dtype": { "type": "enum", "values": ["fp32", "fp16"] }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] },
      "archetypes": [
        { "name": "resnet_stem", "source": "RFC 0019.13 §12.2",
          "values": { "C": [3], "H": [224], "W": ["$q.H"], "R": [7], "pad": [3],
                      "dtype": ["fp32"] } },
        { "name": "half_only",
          "values": { "C": [64], "H": [56], "W": ["$q.H"], "R": [3], "pad": [1],
                      "dtype": ["fp16"] } }
      ],
      "neighbourhood": {
        "C": { "kind": "multiple", "of": 8, "steps": [-2, -1, 0, 1, 2] },
        "H": { "kind": "scale", "factors": [0.5, 1, 2] },
        "W": { "kind": "mirror", "of": "H", "ratios": [1, 2] },
        "R": { "kind": "values", "values": [1, 3, 5, 7] }
      },
      "mixture": { "archetypes": 0.2, "neighbourhood": 0.6, "exploration": 0.2 }
    })");
}

int64_t at(const ProblemPoint& point, const std::string& name)
{
    return std::get<int64_t>(point.at(name));
}

} // namespace

TEST(TestWorkloadSampling, ADrawKeepsAnArchetypesValuesTogether)
{
    // C=3 belongs with H=224 and R=7; per-parameter marginals would lose that.
    const auto metadata = tinyConv();
    std::mt19937_64 rng(1);

    for(int i = 0; i < 50; ++i)
    {
        const auto drawn
            = detail::drawFromArchetype(metadata, metadata.archetypes.front(), ProblemPoint{}, rng);
        ASSERT_TRUE(drawn.has_value());
        EXPECT_EQ(at(*drawn, "C"), 3);
        EXPECT_EQ(at(*drawn, "H"), 224);
        EXPECT_EQ(at(*drawn, "R"), 7);
        EXPECT_EQ(at(*drawn, "pad"), 3);
    }
}

TEST(TestWorkloadSampling, AReferencedValueFollowsWhatWasActuallyDrawn)
{
    // `W: ["$q.H"]` means square: W must follow the drawn H.
    const auto metadata = tinyConv();
    std::mt19937_64 rng(2);

    const auto drawn
        = detail::drawFromArchetype(metadata, metadata.archetypes.front(), ProblemPoint{}, rng);
    ASSERT_TRUE(drawn.has_value());
    EXPECT_EQ(at(*drawn, "W"), at(*drawn, "H"));
}

TEST(TestWorkloadSampling, EveryShippedSdpaArchetypeDrawsWhateverOrderItsKeysParseIn)
{
    // JSON keys parse sorted, so `seqlen_k` precedes the `seqlen_q` it copies; draw order must
    // follow references, not key order.
    for(const std::string operation : {"sdpa_fwd", "sdpa_bwd"})
    {
        const auto metadata = test::shippedOperation(operation);
        ASSERT_FALSE(metadata.archetypes.empty()) << operation;
        const auto defaults
            = test::withDefaultCategoricals(metadata, ProblemPoint{{"dtype", std::string{"bf16"}}});

        std::mt19937_64 rng(4);
        for(const auto& archetype : metadata.archetypes)
        {
            // The archetypes say whether their mask is causal, and the MLA ones their value
            // width.
            auto categorical = defaults;
            for(const auto& [name, values] : archetype.values)
            {
                categorical.erase(name);
            }
            for(int i = 0; i < 20; ++i)
            {
                const auto drawn = detail::drawFromArchetype(metadata, archetype, categorical, rng);
                ASSERT_TRUE(drawn.has_value()) << operation << " " << archetype.name;
                if(archetype.values.at("seqlen_k").front() == "$q.seqlen_q")
                {
                    EXPECT_EQ(at(*drawn, "seqlen_k"), at(*drawn, "seqlen_q"))
                        << operation << " " << archetype.name;
                }
            }
        }
    }
}

TEST(TestWorkloadSampling, AShippedMirrorFollowsThePerturbedValueWhateverOrderItsKeysParseIn)
{
    // Same key-order hazard for neighbourhood mirrors.
    const auto metadata = test::shippedOperation("sdpa_fwd");
    std::mt19937_64 rng(5);
    const ProblemPoint anchor{{"batch", int64_t{4}},
                              {"heads", int64_t{32}},
                              {"heads_kv", int64_t{8}},
                              {"seqlen_q", int64_t{2048}},
                              {"seqlen_k", int64_t{2048}},
                              {"head_dim", int64_t{128}},
                              {"is_causal", true},
                              {"alignment", std::string{"top_left"}},
                              {"dtype", std::string{"bf16"}},
                              {"generate_stats", false},
                              {"form", std::string{"plain"}}};

    const std::set<int64_t> ratios{1, 2, 4, 16};
    for(int i = 0; i < 100; ++i)
    {
        const auto moved = detail::perturbWithinNeighbourhood(metadata, anchor, rng);
        const auto q = at(moved, "seqlen_q");
        const auto k = at(moved, "seqlen_k");
        EXPECT_TRUE(k % q == 0 && ratios.count(k / q) == 1)
            << "seqlen_k=" << k << " does not follow seqlen_q=" << q;
    }
}

TEST(TestWorkloadSampling, AReferenceCycleIsRefusedAtLoad)
{
    // A cycle cannot be drawn in any order.
    const std::string head = R"({
      "schema_version": "1.1", "operation": "bad",
      "parameters": { "A": { "type": "int64" }, "B": { "type": "int64" } },
      "stratification_axis": "working_set", "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] },)";

    expectError(head + R"( "archetypes": [ { "name": "a",
                              "values": { "A": ["$q.B"], "B": ["$q.A"] } } ],
                            "mixture": { "archetypes": 0.5, "exploration": 0.5 } })",
                "cycle");
    expectError(head + R"( "neighbourhood": {
                              "A": { "kind": "mirror", "of": "B" },
                              "B": { "kind": "mirror", "of": "A" } } })",
                "cycle");
    expectError(head + R"( "neighbourhood": {
                              "A": { "kind": "multiple", "of": 8, "steps": [0, 1], "align_to": "B" },
                              "B": { "kind": "multiple", "of": 8, "steps": [0, 1], "align_to": "A" } } })",
                "cycle");
}

TEST(TestWorkloadSampling, AnArchetypeThatContradictsTheCombinationDeclinesRatherThanOverrides)
{
    // Combinations own the categorical axes; overriding dtype would mislabel rows.
    const auto metadata = tinyConv();
    std::mt19937_64 rng(3);

    const ProblemPoint half{{"dtype", std::string{"fp16"}}};
    EXPECT_FALSE(
        detail::drawFromArchetype(metadata, metadata.archetypes.front(), half, rng).has_value());

    const auto matching
        = detail::drawFromArchetype(metadata, metadata.archetypes.back(), half, rng);
    ASSERT_TRUE(matching.has_value());
    EXPECT_EQ(std::get<std::string>(matching->at("dtype")), "fp16");
    EXPECT_EQ(at(*matching, "C"), 64);
}

TEST(TestWorkloadSampling, PerturbationKeepsChannelsAligned)
{
    // Alignment decides which kernels apply; real networks keep C and K aligned to eight.
    const auto metadata = tinyConv();
    std::mt19937_64 rng(4);

    const ProblemPoint anchor{{"C", int64_t{64}},
                              {"H", int64_t{56}},
                              {"W", int64_t{56}},
                              {"R", int64_t{3}},
                              {"pad", int64_t{1}},
                              {"dtype", std::string{"fp32"}}};

    for(int i = 0; i < 200; ++i)
    {
        const auto moved = detail::perturbWithinNeighbourhood(metadata, anchor, rng);
        EXPECT_EQ(at(moved, "C") % 8, 0) << "C drifted off its declared alignment";
        EXPECT_GE(at(moved, "C"), 8);
    }
}

TEST(TestWorkloadSampling, ADistinguishedSmallValueSurvivesAnAlignmentNeighbourhood)
{
    // C=3 is the image stem, not a misaligned 8.
    const auto metadata = tinyConv();
    std::mt19937_64 rng(41);

    const ProblemPoint stem{{"C", int64_t{3}},
                            {"H", int64_t{224}},
                            {"W", int64_t{224}},
                            {"R", int64_t{7}},
                            {"pad", int64_t{3}},
                            {"dtype", std::string{"fp32"}}};

    for(int i = 0; i < 200; ++i)
    {
        const auto moved = detail::perturbWithinNeighbourhood(metadata, stem, rng);
        EXPECT_EQ(at(moved, "C"), 3) << "the three-channel input did not survive perturbation";
    }

    const ProblemPoint body{{"C", int64_t{64}},
                            {"H", int64_t{56}},
                            {"W", int64_t{56}},
                            {"R", int64_t{3}},
                            {"pad", int64_t{1}},
                            {"dtype", std::string{"fp32"}}};
    std::set<int64_t> seen;
    for(int i = 0; i < 200; ++i)
    {
        const auto moved = detail::perturbWithinNeighbourhood(metadata, body, rng);
        EXPECT_EQ(at(moved, "C") % 8, 0);
        seen.insert(at(moved, "C"));
    }
    EXPECT_GT(seen.size(), 1U) << "aligned channels stopped moving";
}

TEST(TestWorkloadSampling, PerturbationActuallyMoves)
{
    // A neighbourhood that never moves would reduce the corpus to its archetypes.
    const auto metadata = tinyConv();
    std::mt19937_64 rng(5);

    const ProblemPoint anchor{{"C", int64_t{64}},
                              {"H", int64_t{56}},
                              {"W", int64_t{56}},
                              {"R", int64_t{3}},
                              {"pad", int64_t{1}},
                              {"dtype", std::string{"fp32"}}};

    std::set<int64_t> channels;
    std::set<int64_t> heights;
    std::set<int64_t> filters;
    for(int i = 0; i < 200; ++i)
    {
        const auto moved = detail::perturbWithinNeighbourhood(metadata, anchor, rng);
        channels.insert(at(moved, "C"));
        heights.insert(at(moved, "H"));
        filters.insert(at(moved, "R"));
    }
    EXPECT_GT(channels.size(), 1U);
    EXPECT_GT(heights.size(), 1U);
    EXPECT_GT(filters.size(), 1U);
}

TEST(TestWorkloadSampling, AHeldValueStaysWhileTheRestMoves)
{
    // A one-row sequence stays one row high; its length, mirroring H, still spreads. Held here
    // only: the other tests move H from the same anchors.
    auto metadata = tinyConv();
    metadata.neighbourhood.at("H").hold = {1};
    std::mt19937_64 rng(8);

    const ProblemPoint anchor{{"C", int64_t{64}},
                              {"H", int64_t{1}},
                              {"W", int64_t{3000}},
                              {"R", int64_t{1}},
                              {"pad", int64_t{0}},
                              {"dtype", std::string{"fp32"}}};

    std::set<int64_t> lengths;
    for(int i = 0; i < 200; ++i)
    {
        const auto moved = detail::perturbWithinNeighbourhood(metadata, anchor, rng);
        EXPECT_EQ(at(moved, "H"), 1);
        lengths.insert(at(moved, "W"));
    }
    EXPECT_GT(lengths.size(), 1U);
}

TEST(TestWorkloadSampling, AMirrorFollowsThePerturbedValueNotTheOriginal)
{
    // W must mirror the perturbed H, not the anchor's.
    const auto metadata = tinyConv();
    std::mt19937_64 rng(6);

    const ProblemPoint anchor{{"C", int64_t{64}},
                              {"H", int64_t{56}},
                              {"W", int64_t{56}},
                              {"R", int64_t{3}},
                              {"pad", int64_t{1}},
                              {"dtype", std::string{"fp32"}}};

    for(int i = 0; i < 100; ++i)
    {
        const auto moved = detail::perturbWithinNeighbourhood(metadata, anchor, rng);
        const auto ratio
            = static_cast<double>(at(moved, "W")) / static_cast<double>(at(moved, "H"));
        EXPECT_TRUE(ratio == 1.0 || ratio == 2.0)
            << "W=" << at(moved, "W") << " does not follow H=" << at(moved, "H");
    }
}

TEST(TestWorkloadSampling, AMirrorKeepsTheAnchorsProportionToWhatItFollows)
{
    // A decode-like anchor (H 1, W 4096) must stay one: W follows the perturbed H at the
    // anchor's own 4096:1, spread by the declared ratios, not at the bare ratios.
    const auto metadata = tinyConv();
    std::mt19937_64 rng(11);

    const ProblemPoint anchor{{"C", int64_t{64}},
                              {"H", int64_t{1}},
                              {"W", int64_t{4096}},
                              {"R", int64_t{3}},
                              {"pad", int64_t{1}},
                              {"dtype", std::string{"fp32"}}};

    for(int i = 0; i < 100; ++i)
    {
        const auto moved = detail::perturbWithinNeighbourhood(metadata, anchor, rng);
        const auto ratio
            = static_cast<double>(at(moved, "W")) / static_cast<double>(at(moved, "H"));
        EXPECT_TRUE(ratio == 4096.0 || ratio == 8192.0)
            << "W=" << at(moved, "W") << " lost the anchor's proportion to H=" << at(moved, "H");
    }
}

TEST(TestWorkloadSampling, AParameterWithNoNeighbourhoodDoesNotDrift)
{
    // Padding is chosen with the filter; moving it independently invents unseen geometries.
    const auto metadata = tinyConv();
    std::mt19937_64 rng(7);

    const ProblemPoint anchor{{"C", int64_t{64}},
                              {"H", int64_t{56}},
                              {"W", int64_t{56}},
                              {"R", int64_t{3}},
                              {"pad", int64_t{1}},
                              {"dtype", std::string{"fp32"}}};

    for(int i = 0; i < 100; ++i)
    {
        const auto moved = detail::perturbWithinNeighbourhood(metadata, anchor, rng);
        EXPECT_EQ(at(moved, "pad"), 1);
        EXPECT_EQ(std::get<std::string>(moved.at("dtype")), "fp32");
    }
}

TEST(TestWorkloadSampling, PerturbationRespectsADeclaredRange)
{
    const auto metadata = metadataFor(R"({
      "schema_version": "1.1",
      "operation": "bounded",
      "parameters": { "heads": { "type": "int64", "range": [1, 96] } },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] },
      "archetypes": [ { "name": "big", "values": { "heads": [96] } } ],
      "neighbourhood": { "heads": { "kind": "scale", "factors": [0.5, 1, 2, 8] } },
      "mixture": { "archetypes": 0.2, "neighbourhood": 0.6, "exploration": 0.2 }
    })");
    std::mt19937_64 rng(8);

    const ProblemPoint anchor{{"heads", int64_t{96}}};
    for(int i = 0; i < 100; ++i)
    {
        const auto moved = detail::perturbWithinNeighbourhood(metadata, anchor, rng);
        EXPECT_GE(at(moved, "heads"), 1);
        EXPECT_LE(at(moved, "heads"), 96) << "a scale factor escaped the declared range";
    }
}

TEST(TestWorkloadSampling, DeclaringAnchorsWithoutAMixtureStillUsesThem)
{
    // Declared archetypes must not be parsed and then ignored.
    const auto metadata = metadataFor(R"({
      "schema_version": "1.1",
      "operation": "defaulted",
      "parameters": { "M": { "type": "int64" } },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] },
      "archetypes": [ { "name": "one", "values": { "M": [128] } } ],
      "neighbourhood": { "M": { "kind": "scale", "factors": [0.5, 1, 2] } }
    })");

    EXPECT_FALSE(metadata.mixture.isExplorationOnly());
    EXPECT_GT(metadata.mixture.archetypes, 0.0);
    EXPECT_GT(metadata.mixture.neighbourhood, 0.0);
    EXPECT_GT(metadata.mixture.exploration, 0.0) << "§5.4 keeps an exploration floor";
}

TEST(TestWorkloadSampling, AnOperationWithNoAnchorsIsExplorationOnly)
{
    const auto metadata = metadataFor(R"({
      "schema_version": "1.0",
      "operation": "plain",
      "parameters": { "M": { "type": "int64" } },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] }
    })");

    EXPECT_TRUE(metadata.mixture.isExplorationOnly());
    EXPECT_DOUBLE_EQ(metadata.mixture.exploration, 1.0);
}

TEST(TestWorkloadSampling, AMalformedDeclarationIsRefusedRatherThanQuietlyWeakened)
{
    // Each would otherwise silently degrade to "no perturbation" or "unanchored".
    const std::string head = R"({
      "schema_version": "1.1", "operation": "bad",
      "parameters": { "M": { "type": "int64" } },
      "stratification_axis": "working_set", "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] },)";

    expectError(head + R"( "archetypes": [ { "name": "a", "values": { "Q": [1] } } ] })",
                "undeclared parameter 'Q'");
    expectError(head + R"( "archetypes": [ { "name": "a", "values": { "M": ["$q.Z"] } } ] })",
                "undeclared parameter 'Z'");
    expectError(head + R"( "neighbourhood": { "M": { "kind": "wobble" } } })",
                "unknown neighbourhood kind");
    expectError(head + R"( "neighbourhood": { "M": { "kind": "scale" } } })", "no factors");
    expectError(head + R"( "neighbourhood": { "M": { "kind": "multiple", "of": 8 } } })",
                "no steps");
    expectError(head + R"( "archetypes": [ { "name": "a", "values": { "M": [1] } } ],
                            "mixture": { "archetypes": 0.5, "neighbourhood": 0.6,
                                         "exploration": 0.2 } })",
                "not 1.0");
    expectError(head + R"( "mixture": { "archetypes": 0.5, "neighbourhood": 0.0,
                                        "exploration": 0.5 } })",
                "asks for archetype samples but none are declared");
}

TEST(TestWorkloadSampling, AShippedAnchorsHeadDimMovesAmongTheWidthsModelsUse)
{
    // head_dim has no scale neighbourhood: an interpolated 100 or 144 is not a shipped model.
    // Both directions reach the shared-KV 512 and absorbed MLA's 576: without them an anchor's
    // neighbours never land on a pair the backward declares.
    const std::set<int64_t> widths{32, 40, 48, 64, 80, 96, 112, 128, 160, 192, 256, 512, 576};
    for(const std::string operation : {"sdpa_fwd", "sdpa_bwd"})
    {
        const auto metadata = test::shippedOperation(operation);
        std::mt19937_64 rng(8);
        const ProblemPoint anchor{{"batch", int64_t{4}},
                                  {"heads", int64_t{32}},
                                  {"heads_kv", int64_t{8}},
                                  {"seqlen_q", int64_t{2048}},
                                  {"seqlen_k", int64_t{2048}},
                                  {"head_dim", int64_t{128}}};
        std::set<int64_t> seen;
        for(int i = 0; i < 300; ++i)
        {
            const auto moved = detail::perturbWithinNeighbourhood(metadata, anchor, rng);
            const auto width = at(moved, "head_dim");
            EXPECT_EQ(widths.count(width), 1U) << operation << " moved head_dim to " << width;
            seen.insert(width);
        }
        EXPECT_GE(seen.size(), 8U) << operation << " barely moves head_dim";
        EXPECT_EQ(seen.count(576), 1U)
            << operation << " never moves head_dim to absorbed MLA's 576";
        EXPECT_EQ(seen.count(512), 1U) << operation << " never moves head_dim to the shared-KV 512";
    }
}

TEST(TestWorkloadSampling,
     AlignedMultipleAndConditionalMirrorKeepGroupedAndDepthwiseChannelsCoherent)
{
    // Group-coupled channel perturbation keeps dense layers dense, grouped layers divisible by
    // groups (and strictly above groups), and depthwise layers moving C, K and groups together.
    const auto metadata = metadataFor(R"({
      "schema_version": "1.1",
      "operation": "grouped_conv",
      "parameters": {
        "C":      { "type": "int64", "range": [1, 4096] },
        "K":      { "type": "int64", "range": [1, 4096] },
        "groups": { "type": "int64", "range": [1, 4096] }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] },
      "archetypes": [ { "name": "a", "values": { "C": [64], "K": [64], "groups": [1] } } ],
      "neighbourhood": {
        "C": {
          "kind": "multiple", "of": 8, "steps": [-4, -2, -1, 0, 1, 2, 4],
          "align_to": "groups", "keep_above_align": true
        },
        "K": {
          "kind": "multiple", "of": 8, "steps": [-4, -2, -1, 0, 1, 2, 4],
          "align_to": "groups", "tie_when_equal": true
        },
        "groups": { "kind": "mirror", "of": "C", "when_equal": true, "hold": [1] }
      },
      "mixture": { "archetypes": 0.2, "neighbourhood": 0.6, "exploration": 0.2 }
    })");
    std::mt19937_64 rng(17);

    // Dense: C and K move independently in steps of 8, groups stays 1; small C=3 stays untouched.
    const ProblemPoint dense{{"C", int64_t{64}}, {"K", int64_t{64}}, {"groups", int64_t{1}}};
    bool sawDifferentCK = false;
    for(int i = 0; i < 120; ++i)
    {
        const auto moved = detail::perturbWithinNeighbourhood(metadata, dense, rng);
        EXPECT_EQ(at(moved, "groups"), 1);
        EXPECT_EQ(at(moved, "C") % 8, 0);
        EXPECT_EQ(at(moved, "K") % 8, 0);
        sawDifferentCK = sawDifferentCK || (at(moved, "C") != at(moved, "K"));
    }
    EXPECT_TRUE(sawDifferentCK) << "dense C and K should move independently";

    const ProblemPoint stem{{"C", int64_t{3}}, {"K", int64_t{64}}, {"groups", int64_t{1}}};
    for(int i = 0; i < 40; ++i)
    {
        const auto moved = detail::perturbWithinNeighbourhood(metadata, stem, rng);
        EXPECT_EQ(at(moved, "C"), 3);
        EXPECT_EQ(at(moved, "groups"), 1);
    }

    // Grouped (groups=32 and groups=10): C and K stay multiples of lcm(8, groups), groups stays
    // fixed, and C stays strictly above groups so grouped anchors never collapse into depthwise.
    for(const auto& [anchorC, anchorK, anchorG] :
        std::vector<std::tuple<int64_t, int64_t, int64_t>>{{128, 128, 32}, {240, 240, 10}})
    {
        const ProblemPoint grouped{{"C", anchorC}, {"K", anchorK}, {"groups", anchorG}};
        std::set<int64_t> seenC;
        bool sawGroupedDiffCK = false;
        for(int i = 0; i < 160; ++i)
        {
            const auto moved = detail::perturbWithinNeighbourhood(metadata, grouped, rng);
            const auto c = at(moved, "C");
            const auto k = at(moved, "K");
            const auto g = at(moved, "groups");
            EXPECT_EQ(g, anchorG);
            EXPECT_EQ(c % 8, 0);
            EXPECT_EQ(c % g, 0);
            EXPECT_EQ(k % 8, 0);
            EXPECT_EQ(k % g, 0);
            EXPECT_GT(c, g) << "grouped anchor collapsed into depthwise";
            seenC.insert(c);
            sawGroupedDiffCK = sawGroupedDiffCK || (c != k);
        }
        EXPECT_GE(seenC.size(), 4U) << "grouped C barely moved for groups=" << anchorG;
        EXPECT_TRUE(sawGroupedDiffCK) << "grouped C and K stayed locked for groups=" << anchorG;
    }

    // Depthwise (small C=16 and large C=96): C moves in steps of 8, groups and K track C.
    for(const int64_t width : {int64_t{16}, int64_t{96}})
    {
        const ProblemPoint depthwise{{"C", width}, {"K", width}, {"groups", width}};
        std::set<int64_t> seen;
        for(int i = 0; i < 120; ++i)
        {
            const auto moved = detail::perturbWithinNeighbourhood(metadata, depthwise, rng);
            const auto c = at(moved, "C");
            const auto k = at(moved, "K");
            const auto g = at(moved, "groups");
            EXPECT_EQ(c % 8, 0);
            EXPECT_LE(std::abs(c - width), 32)
                << "depthwise C jumped outside base alignment window from " << width << " to " << c;
            EXPECT_GT(g, 1);
            EXPECT_EQ(g, c) << "depthwise anchor drifted into grouped";
            EXPECT_EQ(k, c) << "depthwise K lost equality with C";
            seen.insert(c);
        }
        EXPECT_GE(seen.size(), 4U) << "depthwise width barely moved from " << width;
        EXPECT_EQ(seen.count(width - 8), 1U)
            << "depthwise C never stepped down by base alignment from " << width;
        EXPECT_EQ(seen.count(width + 8), 1U)
            << "depthwise C never stepped up by base alignment from " << width;
    }
}

TEST(TestWorkloadSampling, ShippedConvolutionNeighbourhoodPreservesDenseGroupedAndDepthwiseRegimes)
{
    // Directly exercise the four shipped convolution declarations so removing align_to,
    // keep_above_align, tie_when_equal, or the conditional groups mirror from any shipped JSON
    // fails immediately.
    std::mt19937_64 rng(23);
    for(const std::string operation :
        {"conv_fwd", "conv_bwd_data", "conv_bwd_weights", "conv_bias_activation"})
    {
        const auto metadata = test::shippedOperation(operation);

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

TEST(TestWorkloadSampling, AlignedMultipleTracksPerturbedTargetAndSnapsWithinRange)
{
    std::mt19937_64 rng(31);

    // 1. Non-mirroring align_to target that scales before C and K:
    //    - keep_above_align must test the anchor relation (base > anchorAlign), not perturbed
    //      alignVal: scaling G up (16 -> 32) on {C: 32, G: 16} keeps C > 32, and scaling G down
    //      (32 -> 16) on {C: 32, G: 32} allows C == G (16) without spuriously forcing C > 16.
    //    - tie_when_equal must still fire when 1 < base == anchorAlign < hood.of (K=4, G=4 -> 8).
    const auto movingUp = metadataFor(R"({
      "schema_version": "1.1", "operation": "align_scale_up",
      "parameters": {
        "C": { "type": "int64", "range": [1, 4096] },
        "K": { "type": "int64", "range": [1, 4096] },
        "G": { "type": "int64", "range": [1, 4096] }
      },
      "stratification_axis": "working_set", "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] },
      "neighbourhood": {
        "G": { "kind": "scale", "factors": [2.0] },
        "C": { "kind": "multiple", "of": 8, "steps": [-1, 0, 1], "align_to": "G", "keep_above_align": true },
        "K": { "kind": "multiple", "of": 8, "steps": [-1, 0, 1], "align_to": "G", "tie_when_equal": true }
      }
    })");
    const ProblemPoint groupedUp{{"C", int64_t{32}}, {"K", int64_t{64}}, {"G", int64_t{16}}};
    for(int i = 0; i < 40; ++i)
    {
        const auto moved = detail::perturbWithinNeighbourhood(movingUp, groupedUp, rng);
        EXPECT_EQ(at(moved, "G"), 32);
        EXPECT_GT(at(moved, "C"), 32) << "keep_above_align must use anchor G, not perturbed G";
        EXPECT_EQ(at(moved, "C") % 32, 0);
        EXPECT_EQ(at(moved, "K") % 32, 0);
    }
    const ProblemPoint smallTied{{"C", int64_t{32}}, {"K", int64_t{4}}, {"G", int64_t{4}}};
    for(int i = 0; i < 20; ++i)
    {
        const auto moved = detail::perturbWithinNeighbourhood(movingUp, smallTied, rng);
        EXPECT_EQ(at(moved, "G"), 8);
        EXPECT_EQ(at(moved, "K"), 8) << "tie_when_equal must fire even when base < hood.of";
    }

    const auto movingDown = metadataFor(R"({
      "schema_version": "1.1", "operation": "align_scale_down",
      "parameters": {
        "C": { "type": "int64", "range": [1, 4096] },
        "G": { "type": "int64", "range": [1, 4096] }
      },
      "stratification_axis": "working_set", "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] },
      "neighbourhood": {
        "G": { "kind": "scale", "factors": [0.5] },
        "C": { "kind": "multiple", "of": 8, "steps": [-2], "align_to": "G", "keep_above_align": true }
      }
    })");
    const ProblemPoint equalDown{{"C", int64_t{32}}, {"G", int64_t{32}}};
    const auto movedDown = detail::perturbWithinNeighbourhood(movingDown, equalDown, rng);
    EXPECT_EQ(at(movedDown, "G"), 16);
    EXPECT_EQ(at(movedDown, "C"), 16) << "keep_above_align must not trigger when anchor had C == G";

    // 2. Depthwise multiplier (C == G, K == 2 * G): K aligns to perturbed G (not anchor G).
    const auto multMeta = metadataFor(R"({
      "schema_version": "1.1", "operation": "dw_mult",
      "parameters": {
        "C": { "type": "int64", "range": [1, 4096] },
        "K": { "type": "int64", "range": [1, 4096] },
        "G": { "type": "int64", "range": [1, 4096] }
      },
      "stratification_axis": "working_set", "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] },
      "neighbourhood": {
        "C": { "kind": "multiple", "of": 8, "steps": [1], "align_to": "G", "keep_above_align": true },
        "K": { "kind": "multiple", "of": 8, "steps": [0, 1], "align_to": "G", "tie_when_equal": true },
        "G": { "kind": "mirror", "of": "C", "when_equal": true, "hold": [1, 16] }
      }
    })");
    const ProblemPoint dwMult{{"C", int64_t{24}}, {"K", int64_t{48}}, {"G", int64_t{24}}};
    for(int i = 0; i < 20; ++i)
    {
        const auto moved = detail::perturbWithinNeighbourhood(multMeta, dwMult, rng);
        EXPECT_EQ(at(moved, "C"), 32);
        EXPECT_EQ(at(moved, "G"), 32);
        EXPECT_EQ(at(moved, "K") % 32, 0) << "K must align to perturbed G=32, not anchor G=24";
    }
    // Held mirror value >= hood.of (G=16 held): G stays 16, so C must align to lcm(8, 16) = 16.
    const ProblemPoint heldMirror{{"C", int64_t{16}}, {"K", int64_t{32}}, {"G", int64_t{16}}};
    const auto movedHeld = detail::perturbWithinNeighbourhood(multMeta, heldMirror, rng);
    EXPECT_EQ(at(movedHeld, "G"), 16);
    EXPECT_EQ(at(movedHeld, "C"), 32) << "held mirror value must keep C aligned to lcm(8, 16) = 16";

    // 3. Upper-range clamping with non-power-of-2 align_to snaps to lcm(of, alignVal) inside range.
    const auto clampedMeta = metadataFor(R"({
      "schema_version": "1.1", "operation": "clamped_align",
      "parameters": {
        "C": { "type": "int64", "range": [1, 4096] },
        "G": { "type": "int64", "range": [1, 4096] }
      },
      "stratification_axis": "working_set", "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] },
      "neighbourhood": {
        "C": { "kind": "multiple", "of": 8, "steps": [4], "align_to": "G", "keep_above_align": true }
      }
    })");
    const ProblemPoint nearTop{{"C", int64_t{4000}}, {"G", int64_t{10}}};
    const auto movedTop = detail::perturbWithinNeighbourhood(clampedMeta, nearTop, rng);
    EXPECT_EQ(at(movedTop, "C"), 4080);
    EXPECT_EQ(at(movedTop, "C") % 40, 0);
}

TEST(TestWorkloadSampling, MalformedNeighbourhoodCouplingOptionsAreRefused)
{
    const std::string head = R"({
      "schema_version": "1.1", "operation": "bad_couple",
      "parameters": {
        "C": { "type": "int64" },
        "G": { "type": "int64" },
        "dtype": { "type": "enum", "values": ["fp32"] }
      },
      "stratification_axis": "working_set", "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] },)";

    expectError(
        head
            + R"( "neighbourhood": { "C": { "kind": "multiple", "of": 8, "steps": [0, 1], "align_to": "" } } })",
        "non-empty parameter name");
    expectError(
        head
            + R"( "neighbourhood": { "C": { "kind": "multiple", "of": 8, "steps": [0, 1], "align_to": 4 } } })",
        "non-empty parameter name");
    expectError(
        head
            + R"( "neighbourhood": { "C": { "kind": "multiple", "of": 8, "steps": [0, 1], "align_to": "G", "keep_above_align": "yes" } } })",
        "'keep_above_align' must be a boolean");
    expectError(
        head
            + R"( "neighbourhood": { "C": { "kind": "multiple", "of": 8, "steps": [0, 1], "align_to": "G", "tie_when_equal": 1 } } })",
        "'tie_when_equal' must be a boolean");
    expectError(
        head + R"( "neighbourhood": { "G": { "kind": "mirror", "of": "C", "when_equal": 1 } } })",
        "'when_equal' must be a boolean");
    expectError(
        head
            + R"( "neighbourhood": { "C": { "kind": "multiple", "of": 8, "steps": [0, 1], "align_to": "Z" } } })",
        "undeclared parameter 'Z'");
    expectError(
        head
            + R"( "neighbourhood": { "C": { "kind": "multiple", "of": 8, "steps": [0, 1], "align_to": "dtype" } } })",
        "non-integer parameter 'dtype'");
    expectError(
        head
            + R"( "neighbourhood": { "C": { "kind": "multiple", "of": 8, "steps": [0, 1], "align_to": "C" } } })",
        "cannot align to itself");
    expectError(
        head
            + R"( "neighbourhood": { "C": { "kind": "multiple", "of": 8, "steps": [0, 1], "keep_above_align": true } } })",
        "without 'align_to'");
    expectError(
        head
            + R"( "neighbourhood": { "C": { "kind": "multiple", "of": 8, "steps": [0, 1], "tie_when_equal": true } } })",
        "without 'align_to'");
    expectError(
        head
            + R"( "neighbourhood": { "C": { "kind": "scale", "factors": [1, 2], "align_to": "G" } } })",
        "only 'multiple'");
    expectError(
        head
            + R"( "neighbourhood": { "C": { "kind": "scale", "factors": [1, 2], "keep_above_align": true } } })",
        "only 'multiple'");
    expectError(
        head
            + R"( "neighbourhood": { "C": { "kind": "scale", "factors": [1, 2], "tie_when_equal": true } } })",
        "only 'multiple'");
    expectError(
        head
            + R"( "neighbourhood": { "C": { "kind": "scale", "factors": [1, 2], "when_equal": true } } })",
        "only 'mirror'");
    expectError(
        head
            + R"( "neighbourhood": { "C": { "kind": "multiple", "of": 8, "steps": [0, 1], "align_to": "G" }, "G": { "kind": "mirror", "of": "C" } } })",
        "unconditionally mirrors it");
    expectError(
        head
            + R"( "neighbourhood": { "C": { "kind": "multiple", "of": 8, "steps": [0, 1], "align_to": "G" }, "G": { "kind": "mirror", "of": "C", "when_equal": true, "ratios": [1.0, 2.0] } } })",
        "non-unit ratios");
    expectError(
        head
            + R"( "neighbourhood": { "C": { "kind": "multiple", "of": 8, "steps": [0, 1], "align_to": "G", "tie_when_equal": true }, "G": { "kind": "mirror", "of": "C", "when_equal": true } } })",
        "tie_when_equal");
}

} // namespace hipdnn_corpus_gen
