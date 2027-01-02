// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file TestProblemSpace.cpp
 * @brief Covers the one exploration, against declarations the test writes.
 *
 * Exploration is generic: each case drives the same function with different metadata and a
 * known-region oracle instead of an engine.
 */

#include <gtest/gtest.h>

#include <hipdnn_corpus_gen/ProblemSpace.hpp>

#include <nlohmann/json.hpp>

#include "OperationsDir.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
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

/// Two numeric extents and one dtype: the smallest declaration that has both kinds of axis.
OperationMetadata twoDimsAndADtype()
{
    return metadataFor(R"({
      "schema_version": "1.0",
      "operation": "toy",
      "parameters": {
        "M":     { "type": "int64" },
        "N":     { "type": "int64" },
        "dtype": { "type": "enum", "values": ["fp32", "fp16"] }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "createValidMatmulGraph", "source": "x.hpp",
                         "arguments": [] }
    })");
}

const ProblemOracle ACCEPT_EVERYTHING = [](const ProblemPoint&) { return true; };

using test::expectEveryValueNearItsDueShare;
using test::SDPA_FWD_COMBINATIONS;

} // namespace

TEST(TestProblemSpace, EnumeratesEveryDeclaredDtypeRatherThanPickingOne)
{
    // dtype is a declared parameter, so every value is explored.
    ExplorationRequest request;
    request.pointsPerCombination = 10;
    request.seed = 1;

    const auto corpus = exploreProblemSpace(twoDimsAndADtype(), request, ACCEPT_EVERYTHING);

    ASSERT_EQ(corpus.combinations.size(), 2U);
    std::set<std::string> dtypes;
    for(const auto& point : corpus.problems())
    {
        dtypes.insert(std::get<std::string>(point.at("dtype")));
    }
    EXPECT_EQ(dtypes, (std::set<std::string>{"fp16", "fp32"}));
}

TEST(TestProblemSpace, SearchesTheNumericAxesAndEnumeratesTheCategoricalOnes)
{
    ExplorationRequest request;
    request.pointsPerCombination = 20;
    request.seed = 2;

    const auto corpus = exploreProblemSpace(twoDimsAndADtype(), request, ACCEPT_EVERYTHING);

    EXPECT_EQ(corpus.numericParameters, (std::vector<std::string>{"M", "N"}));

    std::set<int64_t> distinctM;
    for(const auto& point : corpus.combinations.front().problems)
    {
        distinctM.insert(std::get<int64_t>(point.at("M")));
    }
    EXPECT_GT(distinctM.size(), 5U);
}

TEST(TestProblemSpace, GivesEveryCombinationItsOwnBudget)
{
    // A shared budget would be spent by whichever combination runs first.
    ExplorationRequest request;
    request.pointsPerCombination = 15;
    request.seed = 3;

    const auto corpus = exploreProblemSpace(twoDimsAndADtype(), request, ACCEPT_EVERYTHING);

    ASSERT_EQ(corpus.combinations.size(), 2U);
    for(const auto& combination : corpus.combinations)
    {
        EXPECT_EQ(combination.problems.size(), 15U) << detail::describe(combination.categorical);
    }
}

TEST(TestProblemSpace, AppliesTheOracleToWholeProblemPoints)
{
    // Engines may couple categorical and numeric axes, so the oracle sees the whole point.
    const ProblemOracle halfOnlySmall = [](const ProblemPoint& point) {
        const auto dtype = std::get<std::string>(point.at("dtype"));
        return dtype == "fp32" || std::get<int64_t>(point.at("M")) <= 64;
    };

    ExplorationRequest request;
    request.pointsPerCombination = 20;
    request.seed = 4;

    const auto corpus = exploreProblemSpace(twoDimsAndADtype(), request, halfOnlySmall);

    ASSERT_FALSE(corpus.problems().empty());
    for(const auto& point : corpus.problems())
    {
        if(std::get<std::string>(point.at("dtype")) == "fp16")
        {
            EXPECT_LE(std::get<int64_t>(point.at("M")), 64);
        }
    }
}

TEST(TestProblemSpace, TheWalkStartsFromThePointsOtherSourcesHold)
{
    // An engine whose kernels serve one exact extent: neither the skeleton (the floor, with no
    // regimes declared) nor a log-uniform draw over [1, 4096] lands on it. A pack geometry or a
    // recorded shape at that extent is a start, from which the walk moves along N; the pooled
    // point itself stays out of the result, as the caller holds it. Its dtype is fp32, and fp16
    // starts from it too, since a geometry hints at a kernel whatever it was recorded under.
    const ProblemOracle onlyM777
        = [](const ProblemPoint& point) { return std::get<int64_t>(point.at("M")) == 777; };
    const ProblemPoint pooled{
        {"M", int64_t{777}}, {"N", int64_t{64}}, {"dtype", std::string("fp32")}};
    const ProblemOracle held = [&pooled](const ProblemPoint& point) { return point == pooled; };

    ExplorationRequest request;
    request.pointsPerCombination = 20;
    request.budgetPerCombination = 4000;
    request.seed = 5;
    EXPECT_TRUE(exploreProblemSpace(twoDimsAndADtype(), request, onlyM777, held).problems().empty())
        << "the extent is found without the pooled point; the test no longer needs it";

    request.seedPoints = {pooled};
    const auto corpus = exploreProblemSpace(twoDimsAndADtype(), request, onlyM777, held);
    ASSERT_EQ(corpus.combinations.size(), 2U);
    for(const auto& combination : corpus.combinations)
    {
        EXPECT_GE(combination.problems.size(), 10U) << detail::describe(combination.categorical);
        for(const auto& point : combination.problems)
        {
            EXPECT_EQ(std::get<int64_t>(point.at("M")), 777);
            EXPECT_NE(point, pooled) << "the pooled point is the caller's, not the search's";
        }
    }
}

namespace
{

/// M and N searched over [1, 4096], the regime skeleton the cross product of the given
/// `common_values`, and @p archetypes (a JSON array) drawn for a fifth of each combination.
OperationMetadata twoIslands(const std::string& mValues,
                             const std::string& nValues,
                             const std::string& archetypes)
{
    return metadataFor(R"({
      "schema_version": "1.0",
      "operation": "toy",
      "parameters": {
        "M": { "type": "int64", "common_values": )"
                       + mValues + R"( },
        "N": { "type": "int64", "common_values": )"
                       + nValues + R"( }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "f", "source": "x.hpp", "arguments": [] },
      "archetypes": )" + archetypes
                       + R"(,
      "mixture": { "archetypes": 0.2, "neighbourhood": 0.0, "exploration": 0.8 }
    })");
}

/// The distinct N of @p corpus's problems at M = @p m.
std::set<int64_t> widthsAt(const ProblemCorpus& corpus, int64_t m)
{
    std::set<int64_t> widths;
    for(const auto& point : corpus.problems())
    {
        if(std::get<int64_t>(point.at("M")) == m)
        {
            widths.insert(std::get<int64_t>(point.at("N")));
        }
    }
    return widths;
}

/// An engine serving small shapes, M <= @p smallM and N <= @p smallN, and an island at M =
/// @p islandM only, N >= @p islandN (above @p smallN): no walk step enters the island, since a
/// point on it needs both M exact and N large, and none leaves, since a step that changes one
/// alone is refused.
ProblemOracle smallAndAnIsland(int64_t smallM, int64_t smallN, int64_t islandM, int64_t islandN)
{
    return [=](const ProblemPoint& point) {
        const auto m = std::get<int64_t>(point.at("M"));
        const auto n = std::get<int64_t>(point.at("N"));
        return (m <= smallM && n <= smallN) || (m == islandM && n >= islandN);
    };
}

} // namespace

TEST(TestProblemSpace, TheWalkAlsoStartsFromAnAdmittedArchetype)
{
    // An engine that serves one exact M, as kernels for one recorded shape do, which only the
    // archetype names. Walks start from at most `restarts` (8) footholds; were the 9 accepted
    // skeleton shapes, or the 9 accepted pooled shapes, taken first, none would start on the
    // island, and it would hold the archetype's one point. Taking turns, a walk starts there
    // and moves along N.
    const auto metadata
        = twoIslands("[1, 2, 4]",
                     "[1, 2, 4]",
                     R"([{ "name": "recorded", "values": { "M": [1050], "N": [2000] } }])");
    ExplorationRequest request;
    for(int64_t m = 1; m <= 3; ++m)
    {
        for(int64_t n = 1; n <= 3; ++n)
        {
            request.seedPoints.push_back(ProblemPoint{{"M", m}, {"N", n}});
        }
    }
    request.pointsPerCombination = 40;
    request.budgetPerCombination = 8000;
    request.seed = 3;
    const auto corpus = exploreProblemSpace(metadata, request, smallAndAnIsland(4, 4, 1050, 8));
    EXPECT_GE(widthsAt(corpus, 1050).size(), 10U) << "no walk started at the archetype";
}

TEST(TestProblemSpace, PooledSeedsTakeTheSameCategoricalFirstEachShapeOnceUpToTheLimit)
{
    const auto seed = [](int64_t extent, const std::string& dtype) {
        detail::SeedShape shape{{}, {extent, extent}};
        if(!dtype.empty())
        {
            shape.categorical["dtype"] = dtype;
        }
        return shape;
    };
    const std::vector<detail::SeedShape> pooled{
        seed(1, "fp16"), seed(2, "fp32"), seed(3, ""), seed(2, "fp16"), seed(4, "fp16")};
    const ProblemPoint fp32{{"dtype", std::string("fp32")}};

    // Recorded under fp32, or under no dtype, first; then the rest; {2, 2} once.
    EXPECT_EQ(detail::pooledSeeds(pooled, fp32, 10),
              (std::vector<Shape>{{2, 2}, {3, 3}, {1, 1}, {4, 4}}));
    EXPECT_EQ(detail::pooledSeeds(pooled, fp32, 3), (std::vector<Shape>{{2, 2}, {3, 3}, {1, 1}}));
}

TEST(TestProblemSpace, TheSearchAccountSaysWhereEachFirstSearchFoundItsFootholds)
{
    // fp32 is served only at the pooled shape's M; fp16 only at M of 2000 or more, which no
    // given seed holds and a log-uniform draw reaches; bf16 not at all.
    const auto metadata = metadataFor(R"({
      "schema_version": "1.0",
      "operation": "toy",
      "parameters": {
        "M":     { "type": "int64" },
        "N":     { "type": "int64" },
        "dtype": { "type": "enum", "values": ["fp32", "fp16", "bf16"] }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "f", "source": "x.hpp", "arguments": [] }
    })");
    int64_t asked = 0;
    const ProblemOracle oracle = [&asked](const ProblemPoint& point) {
        ++asked;
        const auto dtype = std::get<std::string>(point.at("dtype"));
        const auto m = std::get<int64_t>(point.at("M"));
        return (dtype == "fp32" && m == 777) || (dtype == "fp16" && m >= 2000);
    };
    ExplorationRequest request;
    request.pointsPerCombination = 20;
    request.budgetPerCombination = 2000;
    request.seed = 5;
    request.seedPoints = {ProblemPoint{{"M", int64_t{777}}, {"N", int64_t{64}}}};

    const auto corpus = exploreProblemSpace(metadata, request, oracle);
    const auto& account = corpus.search;

    EXPECT_EQ(corpus.constraintAdmissions, asked) << "every oracle query, and only those";
    EXPECT_EQ(account.searched, 3);
    // The pooled shape is fp32's foothold; fp16 and bf16 accepted no given seed, and of those
    // fp16 found one by drawing and bf16 nothing.
    EXPECT_GE(account.seedsAccepted, 1);
    EXPECT_EQ(account.noSeedAccepted, 2);
    EXPECT_EQ(account.recoveredByDraws, 1);
    EXPECT_EQ(account.foundNothing, 1);
    EXPECT_GT(account.drawsAccepted, 0);
    EXPECT_GT(account.drawChecks, account.drawsAccepted);
    EXPECT_GT(account.walkChecks, 0);
    // The checks split each first search's oracle calls: given seeds, draws, walk steps.
    int64_t calls = 0;
    int64_t givenSeeds = 0;
    for(const auto& combination : corpus.combinations)
    {
        calls += combination.stats.oracleCalls;
        givenSeeds += combination.stats.callerSeedAttempts;
    }
    EXPECT_EQ(account.seedChecks, givenSeeds);
    EXPECT_EQ(account.seedChecks + account.drawChecks + account.walkChecks, calls);
}

TEST(TestProblemSpace, TheWalkStartsFromAcrossTheSkeletonNotItsFirstCorner)
{
    // The engine serves small shapes and an island the skeleton reaches at four points, and not
    // the archetype, so only the skeleton starts walks. In grid order the first eight accepted
    // shapes hold M = 1 or 2, so every walk would start on the small shapes and the island would
    // hold only the skeleton's own points; scattered, some walk starts on it.
    const std::set<int64_t> gridWidths{1, 2, 4, 8, 1024, 1536, 2048, 3072};
    const auto metadata
        = twoIslands("[1, 2, 4, 2048]",
                     "[1, 2, 4, 8, 1024, 1536, 2048, 3072]",
                     R"([{ "name": "declined", "values": { "M": [3000], "N": [1] } }])");
    ExplorationRequest request;
    request.pointsPerCombination = 40;
    request.budgetPerCombination = 8000;
    request.seed = 3;
    const auto corpus = exploreProblemSpace(metadata, request, smallAndAnIsland(4, 8, 2048, 1024));
    std::set<int64_t> walked;
    for(const auto width : widthsAt(corpus, 2048))
    {
        if(gridWidths.count(width) == 0)
        {
            walked.insert(width);
        }
    }
    EXPECT_GE(walked.size(), 3U) << "no walk started on the M = 2048 island";
}

TEST(TestProblemSpace, AMultipleTheConstraintsRequireIsTheGranularityTheSearchLandsOn)
{
    // M is a multiple of 8 by the declaration's own constraint: the random starts, the walk and
    // the neighbourhood all land on it, so nothing the search proposes is refused for it, and N,
    // which no constraint aligns, is searched at every integer.
    const auto metadata = metadataFor(R"({
      "schema_version": "1.0",
      "operation": "toy",
      "parameters": { "M": { "type": "int64", "range": [8, 512] },
                      "N": { "type": "int64" } },
      "constraints": [ { "divisible": ["$q.M", 8] } ],
      "stratification_axis": "working_set",
      "regimes": {},
      "archetypes": [ { "name": "a", "values": { "M": [64], "N": [100] } } ],
      "neighbourhood": { "M": { "kind": "scale", "factors": [0.7, 1.3, 2.1] },
                         "N": { "kind": "scale", "factors": [0.7, 1.3] } },
      "graph_builder": { "function": "createValidMatmulGraph", "source": "x.hpp",
                         "arguments": [] }
    })");
    ExplorationRequest request;
    request.pointsPerCombination = 200;
    request.seed = 7;

    const auto corpus = exploreProblemSpace(metadata, request, ACCEPT_EVERYTHING);
    EXPECT_EQ(corpus.constraintRejections, 0) << "the search proposed an M off its multiple";
    EXPECT_GE(corpus.problems().size(), 150U) << "the search found little to judge it by";
    std::set<int64_t> unaligned;
    for(const auto& point : corpus.problems())
    {
        unaligned.insert(std::get<int64_t>(point.at("N")) % 8);
    }
    EXPECT_GT(corpus.combinations.front().fromExploration, 0);
    EXPECT_GT(corpus.combinations.front().fromNeighbourhood, 0);
    EXPECT_GT(unaligned.size(), 1U) << "no constraint aligns N";
}

TEST(TestProblemSpace, OnlyAConstantMultipleTheConstraintsRequireSetsAGranularity)
{
    const auto stepOf = [](const std::string& constraints, const std::string& parameter) {
        const auto metadata = metadataFor(R"({
          "schema_version": "1.0",
          "operation": "toy",
          "parameters": { "M": { "type": "int64" }, "G": { "type": "int64" },
                          "x": { "type": "float64" },
                          "mode": { "type": "enum", "values": ["a", "b"] } },
          "constraints": [)" + constraints + R"(],
          "stratification_axis": "working_set",
          "regimes": {},
          "graph_builder": { "function": "f", "source": "x.hpp", "arguments": [] }
        })");
        const auto* found = metadata.find(parameter);
        return found == nullptr ? int64_t{-1} : found->step;
    };
    EXPECT_EQ(stepOf("", "M"), 1);
    EXPECT_EQ(stepOf(R"({ "divisible": ["$q.M", 32] })", "M"), 32);
    EXPECT_EQ(stepOf(R"({ "==": [{ "%": ["$q.M", 16] }, 0] })", "M"), 16);
    EXPECT_EQ(stepOf(R"({ "==": [0, { "%": ["$q.M", 16] }] })", "M"), 16);
    // Two multiples hold at their least common multiple.
    EXPECT_EQ(stepOf(R"({ "divisible": ["$q.M", 4] }, { "divisible": ["$q.M", 6] })", "M"), 12);
    // A divisor that is another parameter couples the two; it is not a fixed multiple.
    EXPECT_EQ(stepOf(R"({ "divisible": ["$q.M", "$q.G"] })", "M"), 1);
    // Only where it always holds: under a condition it is not the parameter's granularity.
    EXPECT_EQ(
        stepOf(R"({ "or": [{ "==": ["$q.mode", "a"] }, { "divisible": ["$q.M", 8] }] })", "M"), 1);
    EXPECT_EQ(stepOf(R"({ "divisible": ["$q.x", 8] })", "x"), 1);

    // The shipped declarations: MX scales K in blocks of 32, and nothing in hipDNN's definition
    // of attention aligns a head width.
    EXPECT_EQ(test::shippedOperation("mx_matmul").find("K")->step, 32);
    EXPECT_EQ(test::shippedOperation("sdpa_fwd").find("head_dim")->step, 1);
    EXPECT_EQ(test::shippedOperation("sdpa_bwd").find("head_dim")->step, 1);
}

TEST(TestProblemSpace, ProducesOneProblemPerCombinationWhenNothingIsNumeric)
{
    // An all-categorical operation still has problems.
    const auto metadata = metadataFor(R"({
      "schema_version": "1.0",
      "operation": "flags_only",
      "parameters": {
        "dtype":  { "type": "enum", "values": ["fp32", "fp16"] },
        "causal": { "type": "bool" }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] }
    })");

    const auto corpus = exploreProblemSpace(metadata, {}, ACCEPT_EVERYTHING);

    EXPECT_TRUE(corpus.numericParameters.empty());
    EXPECT_EQ(corpus.problems().size(), 4U) << "two dtypes times two boolean values";
}

TEST(TestProblemSpace, SaysSoWhenItDidNotExploreEveryCombination)
{
    // Partial coverage must be reported, not silent.
    const auto metadata = metadataFor(R"({
      "schema_version": "1.0",
      "operation": "many_flags",
      "parameters": {
        "a": { "type": "enum", "values": ["1", "2", "3", "4"] },
        "b": { "type": "enum", "values": ["1", "2", "3", "4"] }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] }
    })");

    ExplorationRequest request;
    request.maxCombinations = 5;

    const auto corpus = exploreProblemSpace(metadata, request, ACCEPT_EVERYTHING);

    // The bound, plus one combination for each declared value the scattered sample missed.
    EXPECT_GE(corpus.combinations.size(), 5U);
    EXPECT_LE(corpus.combinations.size(), 5U + 4U + 4U);
    ASSERT_FALSE(corpus.skippedCombinations.empty());
    EXPECT_NE(corpus.skippedCombinations.front().find("16"), std::string::npos);
}

TEST(TestProblemSpace, HonoursASemanticRangeButNotAnAbsentOne)
{
    // §4.3.2: a declared range binds; an absent one leaves only the ceiling.
    const auto metadata = metadataFor(R"({
      "schema_version": "1.0",
      "operation": "ranged",
      "parameters": {
        "bounded":   { "type": "int64", "range": [2, 8] },
        "unbounded": { "type": "int64" }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] }
    })");

    ExplorationRequest request;
    request.pointsPerCombination = 40;
    request.numericCeiling = 1024;
    request.seed = 7;

    const auto corpus = exploreProblemSpace(metadata, request, ACCEPT_EVERYTHING);

    int64_t widestUnbounded = 0;
    for(const auto& point : corpus.problems())
    {
        const auto bounded = std::get<int64_t>(point.at("bounded"));
        EXPECT_GE(bounded, 2);
        EXPECT_LE(bounded, 8);
        widestUnbounded = std::max(widestUnbounded, std::get<int64_t>(point.at("unbounded")));
    }
    EXPECT_GT(widestUnbounded, 8) << "an undeclared range must not be narrowed to a declared one";
}

TEST(TestProblemSpace, IsReproducibleFromItsSeed)
{
    ExplorationRequest request;
    request.pointsPerCombination = 12;
    request.seed = 9;

    const auto first = exploreProblemSpace(twoDimsAndADtype(), request, ACCEPT_EVERYTHING);
    const auto second = exploreProblemSpace(twoDimsAndADtype(), request, ACCEPT_EVERYTHING);

    request.seed = 10;
    const auto other = exploreProblemSpace(twoDimsAndADtype(), request, ACCEPT_EVERYTHING);

    EXPECT_EQ(first.problems(), second.problems());
    EXPECT_NE(first.problems(), other.problems());
}

TEST(TestProblemSpace, AnAllCategoricalDeclarationKeepsItsConstraintsAndExclusions)
{
    // With no numeric parameter there is no search, but a constraint still forbids a
    // combination and a held point is still not offered again.
    const auto metadata = metadataFor(R"({
      "schema_version": "1.0",
      "operation": "toy_unary",
      "parameters": {
        "mode":  { "type": "enum", "values": ["RELU_FWD", "TANH_FWD"] },
        "dtype": { "type": "enum", "values": ["fp32", "fp16"] }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] },
      "constraints": [ { "or": [ { "!=": ["$q.dtype", "fp16"] },
                                 { "==": ["$q.mode", "RELU_FWD"] } ] } ]
    })");
    const ProblemOracle heldFp32Relu = [](const ProblemPoint& point) {
        return std::get<std::string>(point.at("mode")) == "RELU_FWD"
               && std::get<std::string>(point.at("dtype")) == "fp32";
    };

    const auto corpus
        = exploreProblemSpace(metadata, ExplorationRequest{}, ACCEPT_EVERYTHING, heldFp32Relu);

    std::set<std::string> found;
    for(const auto& point : corpus.problems())
    {
        found.insert(std::get<std::string>(point.at("mode")) + "/"
                     + std::get<std::string>(point.at("dtype")));
    }
    EXPECT_EQ(found, (std::set<std::string>{"TANH_FWD/fp32", "RELU_FWD/fp16"}));
}

TEST(TestProblemSpace, ACappedCategoricalSpaceStillHoldsEveryDeclaredValue)
{
    // 4 x 4 x 4 combinations capped at 8: a prefix would keep two values of the first
    // parameter; every value of every parameter must still reach the corpus.
    const auto metadata = metadataFor(R"({
      "schema_version": "1.0",
      "operation": "toy_modes",
      "parameters": {
        "a": { "type": "enum", "values": ["a0", "a1", "a2", "a3"] },
        "b": { "type": "enum", "values": ["b0", "b1", "b2", "b3"] },
        "c": { "type": "enum", "values": ["c0", "c1", "c2", "c3"] }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] }
    })");
    ExplorationRequest request;
    request.maxCombinations = 8;

    const auto corpus = exploreProblemSpace(metadata, request, ACCEPT_EVERYTHING);

    std::map<std::string, std::set<std::string>> seen;
    for(const auto& point : corpus.problems())
    {
        for(const auto& [name, value] : point)
        {
            seen[name].insert(std::get<std::string>(value));
        }
    }
    for(const auto& name : {"a", "b", "c"})
    {
        EXPECT_EQ(seen[name].size(), 4U) << name;
    }
    EXPECT_FALSE(corpus.skippedCombinations.empty()) << "the cap is still reported";
}

TEST(TestProblemSpace, DeclaredConstraintsKeepInvalidPointsOutOfTheSearch)
{
    // Ranges bound a parameter against constants; relations such as filter <= input need
    // declared constraints.
    const auto metadata = metadataFor(R"({
      "schema_version": "1.0",
      "operation": "toy_conv",
      "parameters": { "H": { "type": "int64" }, "R": { "type": "int64" } },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] },
      "constraints": [ { "<=": ["$q.R", "$q.H"] } ]
    })");

    EXPECT_TRUE(
        detail::satisfiesConstraints(metadata, ProblemPoint{{"H", int64_t{8}}, {"R", int64_t{3}}}));
    EXPECT_FALSE(
        detail::satisfiesConstraints(metadata, ProblemPoint{{"H", int64_t{3}}, {"R", int64_t{8}}}));

    ExplorationRequest request;
    request.pointsPerCombination = 25;
    request.seed = 21;

    const auto corpus = exploreProblemSpace(metadata, request, ACCEPT_EVERYTHING);
    ASSERT_FALSE(corpus.problems().empty()) << "a satisfiable constraint must not empty the space";
    for(const auto& point : corpus.problems())
    {
        EXPECT_LE(std::get<int64_t>(point.at("R")), std::get<int64_t>(point.at("H")));
    }
}

TEST(TestProblemSpace, AnUnevaluableConstraintRejectsRatherThanAdmits)
{
    // A valid compiled expression may still be undefined for a problem.
    const auto metadata = metadataFor(R"({
      "schema_version": "1.0",
      "operation": "toy",
      "parameters": { "H": { "type": "int64" } },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] },
      "constraints": [ { "<=": [{"/": ["$q.H", 0]}, 1] } ]
    })");

    EXPECT_FALSE(detail::satisfiesConstraints(metadata, ProblemPoint{{"H", int64_t{8}}}));
}

namespace
{

/// An engine that serves one dtype only, so one combination must carry the whole corpus.
ProblemOracle servesOnlyFp16(int64_t mLimit, int64_t nLimit, std::map<std::string, int64_t>* asked)
{
    return [=](const ProblemPoint& point) {
        const auto dtype = std::get<std::string>(point.at("dtype"));
        if(asked != nullptr)
        {
            ++(*asked)[dtype];
        }
        return dtype == "fp16" && std::get<int64_t>(point.at("M")) <= mLimit
               && std::get<int64_t>(point.at("N")) <= nLimit;
    };
}

} // namespace

TEST(TestProblemSpace, GrowsAServedCombinationToTheCorpusTarget)
{
    ExplorationRequest request;
    request.pointsPerCombination = 10;
    request.numericCeiling = 256;
    request.corpusTarget = 80;
    request.seed = 11;

    const auto corpus
        = exploreProblemSpace(twoDimsAndADtype(), request, servesOnlyFp16(256, 256, nullptr));

    EXPECT_GE(corpus.problems().size(), 80U) << "stopped at the first-pass target";
    EXPECT_TRUE(corpus.shortfall.empty());
    for(const auto& point : corpus.problems())
    {
        EXPECT_EQ(std::get<std::string>(point.at("dtype")), "fp16");
    }
}

TEST(TestProblemSpace, ReturnsFewerOnlyWhenTheServedRegionIsSpent)
{
    // Nine served points exist; asking for fifty returns nine and reports saturation.
    ExplorationRequest request;
    request.pointsPerCombination = 4;
    request.numericCeiling = 64;
    request.corpusTarget = 50;
    request.seed = 12;

    const auto corpus
        = exploreProblemSpace(twoDimsAndADtype(), request, servesOnlyFp16(3, 3, nullptr));

    EXPECT_LE(corpus.problems().size(), 9U);
    ASSERT_FALSE(corpus.shortfall.empty());
    bool sawSaturated = false;
    for(const auto& combination : corpus.combinations)
    {
        if(!combination.problems.empty())
        {
            EXPECT_TRUE(combination.saturated) << detail::describe(combination.categorical);
            EXPECT_FALSE(combination.searchCapped);
            sawSaturated = true;
        }
    }
    EXPECT_TRUE(sawSaturated);
}

TEST(TestProblemSpace, DoesNotGrowACombinationTheEngineDeclines)
{
    // Growing a declined combination would only re-prove that it serves nothing.
    ExplorationRequest request;
    request.pointsPerCombination = 10;
    request.numericCeiling = 256;
    request.seed = 13;

    std::map<std::string, int64_t> firstPassOnly;
    exploreProblemSpace(twoDimsAndADtype(), request, servesOnlyFp16(256, 256, &firstPassOnly));

    request.corpusTarget = 80;
    std::map<std::string, int64_t> grown;
    exploreProblemSpace(twoDimsAndADtype(), request, servesOnlyFp16(256, 256, &grown));

    EXPECT_EQ(grown["fp32"], firstPassOnly["fp32"]);
    EXPECT_GT(grown["fp16"], firstPassOnly["fp16"]);
}

TEST(TestProblemSpace, ReportsABudgetLimitAsASearchLimitNotAnEngineLimit)
{
    // Budget-limited is not saturated: more points exist.
    ExplorationRequest request;
    request.pointsPerCombination = 5;
    request.budgetPerCombination = 60;
    request.budgetGrowthLimit = 1;
    request.numericCeiling = 4096;
    request.corpusTarget = 2000;
    request.seed = 14;

    const auto corpus
        = exploreProblemSpace(twoDimsAndADtype(), request, servesOnlyFp16(4096, 4096, nullptr));

    ASSERT_FALSE(corpus.shortfall.empty());
    bool sawCapped = false;
    for(const auto& combination : corpus.combinations)
    {
        if(!combination.problems.empty())
        {
            EXPECT_TRUE(combination.searchCapped);
            EXPECT_FALSE(combination.saturated);
            sawCapped = true;
        }
    }
    EXPECT_TRUE(sawCapped);
}

TEST(TestProblemSpace, AnEngineThatServesOnlyHeldPointsIsSearchedNotDeclined)
{
    // rocKE serves only pack geometries the caller already holds; the search must still run
    // and report nothing new rather than treat the engine as declining.
    ExplorationRequest request;
    request.pointsPerCombination = 4;
    request.numericCeiling = 64;
    request.corpusTarget = 50;
    request.seed = 15;

    const ProblemOracle heldAll = [](const ProblemPoint& point) {
        return std::get<int64_t>(point.at("M")) <= 3 && std::get<int64_t>(point.at("N")) <= 3;
    };
    const auto corpus
        = exploreProblemSpace(twoDimsAndADtype(), request, servesOnlyFp16(3, 3, nullptr), heldAll);

    EXPECT_TRUE(corpus.problems().empty()) << "returned a point the caller already held";
    ASSERT_FALSE(corpus.shortfall.empty());
    bool sawFp16 = false;
    for(const auto& combination : corpus.combinations)
    {
        if(std::get<std::string>(combination.categorical.at("dtype")) == "fp16")
        {
            EXPECT_TRUE(combination.saturated) << "a served combination was never grown";
            sawFp16 = true;
        }
    }
    EXPECT_TRUE(sawFp16);
}

TEST(TestProblemSpace, HeldPointsDoNotWallTheSearchOffFromTheRestOfTheRegion)
{
    // Held points must not be treated as refused, or they fence the walk in.
    ExplorationRequest request;
    request.pointsPerCombination = 10;
    request.numericCeiling = 256;
    request.corpusTarget = 60;
    request.seed = 16;

    const ProblemOracle heldHalf
        = [](const ProblemPoint& point) { return std::get<int64_t>(point.at("M")) % 2 == 0; };
    const auto corpus = exploreProblemSpace(
        twoDimsAndADtype(), request, servesOnlyFp16(256, 256, nullptr), heldHalf);

    EXPECT_GE(corpus.problems().size(), 60U);
    EXPECT_TRUE(corpus.shortfall.empty());
    for(const auto& point : corpus.problems())
    {
        EXPECT_NE(std::get<int64_t>(point.at("M")) % 2, 0) << "returned a held point";
    }
}

TEST(TestProblemSpace, ACorpusExcludingAnEarlierOneStillReachesItsCount)
{
    // `--exclude-corpus`: the earlier corpus took the small shapes, where log-uniform footholds
    // land. Those configurations are valid and held, as CorpusGen holds them, so the walk
    // starts on them and moves past them to shapes no corpus has yet.
    ExplorationRequest request;
    request.pointsPerCombination = 10;
    request.numericCeiling = 256;
    request.corpusTarget = 60;
    request.seed = 17;

    const ProblemOracle inEarlierCorpus = [](const ProblemPoint& point) {
        return std::get<int64_t>(point.at("M")) <= 64 && std::get<int64_t>(point.at("N")) <= 64;
    };
    const auto corpus = exploreProblemSpace(
        twoDimsAndADtype(), request, servesOnlyFp16(256, 256, nullptr), inEarlierCorpus);

    EXPECT_GE(corpus.problems().size(), 60U);
    EXPECT_TRUE(corpus.shortfall.empty());
    for(const auto& point : corpus.problems())
    {
        EXPECT_FALSE(inEarlierCorpus(point)) << "returned a point of the excluded corpus";
    }
}

TEST(TestProblemSpace, ReportsTheServedEdgesOfEveryCombinationNotOnlyOfWhatItSelected)
{
    // The edges come from every point the engine accepted, so they bound the selection; and
    // each is a served point, inside the region the oracle describes.
    const ProblemOracle bounded = [](const ProblemPoint& point) {
        return std::get<int64_t>(point.at("M")) <= 300 && std::get<int64_t>(point.at("N")) <= 50;
    };
    ExplorationRequest request;
    request.pointsPerCombination = 8;
    request.seed = 11;

    const auto corpus = exploreProblemSpace(twoDimsAndADtype(), request, bounded);

    for(const auto& combination : corpus.combinations)
    {
        ASSERT_EQ(combination.lowest.size(), 2U);
        ASSERT_EQ(combination.highest.size(), 2U);
        for(size_t d = 0; d < 2; ++d)
        {
            const auto& name = corpus.numericParameters[d];
            const auto low = std::get<int64_t>(combination.lowest[d].at(name));
            const auto high = std::get<int64_t>(combination.highest[d].at(name));
            EXPECT_TRUE(bounded(combination.lowest[d]));
            EXPECT_TRUE(bounded(combination.highest[d]));
            EXPECT_EQ(combination.lowest[d].at("dtype"), combination.categorical.at("dtype"));
            for(const auto& point : combination.problems)
            {
                EXPECT_LE(low, std::get<int64_t>(point.at(name)));
                EXPECT_GE(high, std::get<int64_t>(point.at(name)));
            }
        }
    }
    // Reproducible from the seed, ties included.
    const auto again = exploreProblemSpace(twoDimsAndADtype(), request, bounded);
    EXPECT_EQ(detail::describe(again.combinations.front().highest.front()),
              detail::describe(corpus.combinations.front().highest.front()));
}

TEST(TestProblemSpace, NothingServedHasNoEdges)
{
    ExplorationRequest request;
    request.pointsPerCombination = 4;
    request.budgetPerCombination = 200;
    request.probeBudget = 100;
    const auto corpus = exploreProblemSpace(
        twoDimsAndADtype(), request, [](const ProblemPoint&) { return false; });
    ASSERT_FALSE(corpus.combinations.empty());
    for(const auto& combination : corpus.combinations)
    {
        EXPECT_TRUE(combination.lowest.empty());
        EXPECT_TRUE(combination.highest.empty());
    }
}

namespace
{

/// Two combinations, each with an archetype list and neighbourhoods wide enough that the
/// anchored draws are not limited by the number of distinct points they can reach.
OperationMetadata anchoredToy()
{
    return metadataFor(R"({
      "schema_version": "1.0",
      "operation": "toy",
      "parameters": {
        "M":     { "type": "int64" },
        "N":     { "type": "int64" },
        "dtype": { "type": "enum", "values": ["fp32", "fp16"] }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "createValidMatmulGraph", "source": "x.hpp",
                         "arguments": [] },
      "archetypes": [
        { "name": "layers",
          "values": { "M": [64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536],
                      "N": [64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536] } }
      ],
      "neighbourhood": {
        "M": { "kind": "scale", "factors": [0.5, 0.75, 1, 1.5, 2] },
        "N": { "kind": "scale", "factors": [0.5, 1, 2] }
      },
      "mixture": { "archetypes": 0.2, "neighbourhood": 0.6, "exploration": 0.2 }
    })");
}

std::vector<std::string> described(const ProblemCorpus& corpus)
{
    std::vector<std::string> out;
    for(const auto& point : corpus.problems())
    {
        out.push_back(detail::describe(point));
    }
    return out;
}

} // namespace

TEST(TestProblemSpace, TheAnchoredShareCollapsesAtALargeCountUnlessAnchorScalingHoldsIt)
{
    // The declared mixture is 80% anchored. The fixed quotas give each combination a few
    // anchored draws however large the corpus, so at a large count the corpus is exploration;
    // anchor scaling sizes the quotas to the target.
    ExplorationRequest request;
    request.pointsPerCombination = 10;
    request.corpusTarget = 300;
    request.seed = 6;

    const auto fixed = exploreProblemSpace(anchoredToy(), request, ACCEPT_EVERYTHING);
    request.anchorScaling = true;
    const auto scaled = exploreProblemSpace(anchoredToy(), request, ACCEPT_EVERYTHING);

    ASSERT_GE(fixed.problems().size(), 300U);
    ASSERT_GE(scaled.problems().size(), 300U);
    EXPECT_LT(fixed.anchoredShare(), 0.2);
    // Growth past the target is made of exploration, so the realised share sits below the
    // declared 0.8; the point is that it is not the few percent the fixed quotas leave.
    EXPECT_GT(scaled.anchoredShare(), 0.4);
}

namespace
{

/// Sixteen combinations (the values of `mode`), each fitting every archetype in @p archetypes
/// (a JSON array), drawn for a fifth of each combination's points.
OperationMetadata sixteenCombinations(const std::string& archetypes)
{
    return metadataFor(R"({
      "schema_version": "1.0",
      "operation": "toy",
      "parameters": {
        "M":    { "type": "int64" },
        "N":    { "type": "int64" },
        "mode": { "type": "enum", "values": ["a", "b", "c", "d", "e", "f", "g", "h",
                                             "i", "j", "k", "l", "m", "n", "o", "p"] }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "f", "source": "x.hpp", "arguments": [] },
      "archetypes": )" + archetypes
                       + R"(,
      "mixture": { "archetypes": 0.2, "neighbourhood": 0.0, "exploration": 0.8 }
    })");
}

} // namespace

TEST(TestProblemSpace, EachCombinationStartsItsArchetypeDrawsWhereTheSeedSays)
{
    // Five points a combination leave one archetype draw. Were every combination to start at
    // the first declared archetype, it would take every one of them and the second would hold
    // only the draw that makes sure of it once.
    const auto metadata = sixteenCombinations(R"([
        { "name": "first",  "values": { "M": [100], "N": [100] } },
        { "name": "second", "values": { "M": [200], "N": [200] } }])");
    ExplorationRequest request;
    request.pointsPerCombination = 5;
    request.budgetPerCombination = 400;
    request.seed = 6;
    const auto corpus = exploreProblemSpace(metadata, request, ACCEPT_EVERYTHING);
    ASSERT_EQ(corpus.archetypes.size(), 2U);
    EXPECT_GE(corpus.archetypes[0].admitted, 4);
    EXPECT_GE(corpus.archetypes[1].admitted, 4);
    EXPECT_EQ(corpus.archetypes[0].admitted + corpus.archetypes[1].admitted, 17)
        << "one draw per combination, and the second archetype's own in the first";
}

TEST(TestProblemSpace, EveryArchetypeIsDrawnOnceEvenWhereItsShareRoundsToNone)
{
    // Two points a combination leave the archetype share at 0.4 of a problem, which rounds to
    // none, so no quota draws one; each archetype is still drawn until one point is admitted.
    // One the engine refuses is tried a bounded number of times and kept for the report.
    const auto metadata = sixteenCombinations(R"([
        { "name": "served",  "values": { "M": [100], "N": [100] } },
        { "name": "refused", "values": { "M": [3000], "N": [100] } }])");
    const ProblemOracle not3000
        = [](const ProblemPoint& point) { return std::get<int64_t>(point.at("M")) != 3000; };
    ExplorationRequest request;
    request.pointsPerCombination = 2;
    request.budgetPerCombination = 400;
    request.seed = 6;
    const auto corpus = exploreProblemSpace(metadata, request, not3000);
    ASSERT_EQ(corpus.archetypes.size(), 2U);

    const auto& served = corpus.archetypes[0];
    EXPECT_EQ(served.admitted, 1) << "drawn until admitted once, then left to the quotas";
    const auto problems = corpus.problems();
    EXPECT_EQ(std::count_if(problems.begin(),
                            problems.end(),
                            [](const ProblemPoint& point) {
                                return std::get<int64_t>(point.at("M")) == 100
                                       && std::get<int64_t>(point.at("N")) == 100;
                            }),
              1);

    const auto& refused = corpus.archetypes[1];
    EXPECT_EQ(refused.admitted, 0);
    EXPECT_EQ(refused.refusedByOracle, refused.drawn);
    EXPECT_GT(refused.drawn, 0);
    EXPECT_LE(refused.drawn, 64) << "the tries for an archetype nothing admits are bounded";
    // Enough refused points are kept to tell refusal reasons apart, within a bound.
    EXPECT_EQ(
        refused.refused.size(),
        std::min(static_cast<size_t>(refused.refusedByOracle), ArchetypeTally::MAX_REFUSED_KEPT));
    EXPECT_GT(refused.refused.size(), 1U);
    for(const auto& point : refused.refused)
    {
        EXPECT_EQ(std::get<int64_t>(point.at("M")), 3000);
    }

    // The rounding is reported once, not as a refusal in every combination.
    const auto& skipped = corpus.skippedCombinations;
    EXPECT_EQ(std::count_if(skipped.begin(),
                            skipped.end(),
                            [](const std::string& line) {
                                return line.find("no declared archetype") != std::string::npos;
                            }),
              0);
    EXPECT_EQ(std::count_if(skipped.begin(),
                            skipped.end(),
                            [](const std::string& line) {
                                return line.find("rounds to none") != std::string::npos;
                            }),
              1);
}

TEST(TestProblemSpace, AnArchetypeDrawIsAdmittedHeldOrRefusedAndCountedOnce)
{
    // One archetype the caller already holds, one that breaks the declared N <= M, one the
    // engine refuses and one it serves: each draw lands in one outcome.
    const auto metadata = metadataFor(R"({
      "schema_version": "1.0",
      "operation": "toy",
      "parameters": {
        "M":    { "type": "int64" },
        "N":    { "type": "int64" },
        "mode": { "type": "enum", "values": ["a", "b", "c", "d"] }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "f", "source": "x.hpp", "arguments": [] },
      "constraints": [ { "<=": ["$q.N", "$q.M"] } ],
      "archetypes": [
        { "name": "held",    "values": { "M": [100],  "N": [100] } },
        { "name": "broken",  "values": { "M": [10],   "N": [500] } },
        { "name": "refused", "values": { "M": [3000], "N": [100] } },
        { "name": "served",  "values": { "M": [200],  "N": [50] } }],
      "mixture": { "archetypes": 0.4, "neighbourhood": 0.0, "exploration": 0.6 }
    })");
    const ProblemOracle not3000
        = [](const ProblemPoint& point) { return std::get<int64_t>(point.at("M")) != 3000; };
    const ProblemOracle held = [](const ProblemPoint& point) {
        return std::get<int64_t>(point.at("M")) == 100 && std::get<int64_t>(point.at("N")) == 100;
    };
    ExplorationRequest request;
    request.pointsPerCombination = 10;
    request.budgetPerCombination = 400;
    request.seed = 6;
    const auto corpus = exploreProblemSpace(metadata, request, not3000, held);
    ASSERT_EQ(corpus.archetypes.size(), 4U);

    for(const auto& tally : corpus.archetypes)
    {
        EXPECT_GT(tally.drawn, 0) << tally.name;
        EXPECT_EQ(tally.drawn,
                  tally.refusedByConstraints + tally.refusedByOracle + tally.admitted + tally.held)
            << tally.name;
    }
    const auto& heldTally = corpus.archetypes[0];
    EXPECT_EQ(heldTally.held, heldTally.drawn);
    EXPECT_EQ(heldTally.admitted, 0) << "the caller's point is not the search's";
    const auto& broken = corpus.archetypes[1];
    EXPECT_EQ(broken.refusedByConstraints, broken.drawn);
    EXPECT_TRUE(broken.refused.empty()) << "the oracle was never asked";
    const auto& refused = corpus.archetypes[2];
    EXPECT_EQ(refused.refusedByOracle, refused.drawn);
    EXPECT_GE(corpus.archetypes[3].admitted, 1);
}

TEST(TestProblemSpace, AnArchetypeWhoseOnlyPointAnotherArchetypeDrewCountsItsRepeats)
{
    // Two archetypes name the same single point. Whichever the seed tries first is admitted; the
    // other's draws are repeats, not put to the checks, and counted as such rather than lost.
    const auto metadata = metadataFor(R"({
      "schema_version": "1.0",
      "operation": "toy",
      "parameters": { "M": { "type": "int64" }, "N": { "type": "int64" } },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "f", "source": "x.hpp", "arguments": [] },
      "archetypes": [
        { "name": "first", "values": { "M": [200], "N": [50] } },
        { "name": "twin",  "values": { "M": [200], "N": [50] } }],
      "mixture": { "archetypes": 0.4, "neighbourhood": 0.0, "exploration": 0.6 }
    })");
    const ProblemOracle any = [](const ProblemPoint&) { return true; };
    ExplorationRequest request;
    request.pointsPerCombination = 10;
    request.budgetPerCombination = 400;
    request.seed = 6;
    const auto corpus = exploreProblemSpace(metadata, request, any);
    ASSERT_EQ(corpus.archetypes.size(), 2U);

    const auto& admitted
        = corpus.archetypes[0].admitted > 0 ? corpus.archetypes[0] : corpus.archetypes[1];
    const auto& repeated
        = corpus.archetypes[0].admitted > 0 ? corpus.archetypes[1] : corpus.archetypes[0];
    EXPECT_EQ(admitted.admitted, 1);
    EXPECT_EQ(repeated.admitted, 0);
    EXPECT_EQ(repeated.drawn, 0) << "a repeat is not put to the checks";
    EXPECT_GT(repeated.repeated, 0) << repeated.name;
}

TEST(TestProblemSpace, PooledShapesCountsOneGeometryOnce)
{
    // A pack or a model-shapes file records one geometry under several dtypes; the walk starts
    // from the geometry, so the account counts it once.
    const ProblemPoint fp32{
        {"M", int64_t{777}}, {"N", int64_t{64}}, {"dtype", std::string("fp32")}};
    const ProblemPoint fp16{
        {"M", int64_t{777}}, {"N", int64_t{64}}, {"dtype", std::string("fp16")}};
    const ProblemPoint other{
        {"M", int64_t{96}}, {"N", int64_t{64}}, {"dtype", std::string("fp16")}};
    ExplorationRequest request;
    request.pointsPerCombination = 4;
    request.seed = 4;
    request.seedPoints = {fp32, fp16, other};
    const auto corpus = exploreProblemSpace(twoDimsAndADtype(), request, ACCEPT_EVERYTHING);
    EXPECT_EQ(corpus.search.pooledShapes, 2);
}

TEST(TestProblemSpace, ACombinationWhoseArchetypeDrawsAreAllRefusedSaysSoNotThatNoneDescribesIt)
{
    const auto metadata = sixteenCombinations(R"([
        { "name": "refused", "values": { "M": [3000], "N": [100] } }])");
    const ProblemOracle not3000
        = [](const ProblemPoint& point) { return std::get<int64_t>(point.at("M")) != 3000; };
    ExplorationRequest request;
    request.pointsPerCombination = 10;
    request.budgetPerCombination = 400;
    request.seed = 6;
    const auto corpus = exploreProblemSpace(metadata, request, not3000);

    const auto said = [&corpus](const std::string& words) {
        const auto& skipped = corpus.skippedCombinations;
        return std::count_if(skipped.begin(), skipped.end(), [&words](const std::string& line) {
            return line.find(words) != std::string::npos;
        });
    };
    EXPECT_EQ(said("drawn, all refused"), 16);
    EXPECT_EQ(said("no declared archetype describes"), 0);
}

TEST(TestProblemSpace, AnchorScalingNeverShrinksTheFixedQuotasAndNeedsATarget)
{
    // max(pointsPerCombination, target / combinations): a target the first pass already covers,
    // or none, leaves the corpus exactly as it was.
    ExplorationRequest request;
    request.pointsPerCombination = 10;
    request.seed = 7;

    for(const int64_t target : {int64_t{0}, int64_t{12}})
    {
        request.corpusTarget = target;
        request.anchorScaling = false;
        const auto fixed = exploreProblemSpace(anchoredToy(), request, ACCEPT_EVERYTHING);
        request.anchorScaling = true;
        const auto scaled = exploreProblemSpace(anchoredToy(), request, ACCEPT_EVERYTHING);
        EXPECT_EQ(described(scaled), described(fixed)) << "target " << target;
    }
}

namespace
{

/// Each combination's result of an anchor-scaled run toward 120 problems over a declaration
/// whose `layout` c is empty, with the values of `layout` weighted or not.
std::vector<CombinationResult> anchorScaledOverAnEmptyLayout(bool weighted)
{
    const auto metadata = metadataFor(std::string(R"({
      "schema_version": "1.0",
      "operation": "toy",
      "parameters": {
        "M":      { "type": "int64" },
        "N":      { "type": "int64" },
        "layout": { "type": "enum", "values": ["a", "b", "c"])")
                                      + (weighted ? R"(,
                    "weights": {"a": 1, "b": 1, "c": 1})"
                                                  : "")
                                      + R"( }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "createValidMatmulGraph", "source": "x.hpp",
                         "arguments": [] },
      "constraints": [ { "!=": ["$q.layout", "c"] } ],
      "archetypes": [
        { "name": "layers",
          "values": { "M": [64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536],
                      "N": [64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536] } }
      ],
      "neighbourhood": {
        "M": { "kind": "scale", "factors": [0.5, 0.75, 1, 1.5, 2] },
        "N": { "kind": "scale", "factors": [0.5, 1, 2] }
      },
      "mixture": { "archetypes": 0.25, "neighbourhood": 0.5, "exploration": 0.25 }
    })");
    ExplorationRequest request;
    request.pointsPerCombination = 2;
    request.corpusTarget = 120;
    request.anchorScaling = true;
    request.seed = 8;

    return exploreProblemSpace(metadata, request, ACCEPT_EVERYTHING).combinations;
}

void expectTheTargetSharedOverTheLiveCombinations(const std::vector<CombinationResult>& result)
{
    int64_t fromArchetypes = 0;
    for(const auto& combination : result)
    {
        if(!combination.problems.empty())
        {
            // The quarter of 120 / 2.
            EXPECT_EQ(combination.fromArchetypes, 15) << detail::describe(combination.categorical);
        }
        fromArchetypes += combination.fromArchetypes;
    }
    EXPECT_EQ(fromArchetypes, 30);
}

} // namespace

TEST(TestProblemSpace, AnchorScalingSharesTheTargetOverTheCombinationsThatCanHoldAProblem)
{
    // Layout c is empty by the declaration, so the corpus is split over layouts a and b: each
    // gets half of the target, not a third, and the quotas sum to the target.
    expectTheTargetSharedOverTheLiveCombinations(anchorScaledOverAnEmptyLayout(true));
}

TEST(TestProblemSpace, AnchorScalingSharesTheTargetOverTheLiveCombinationsOfAnUnweightedDeclaration)
{
    // The same split when no value is weighted: a combination the declaration empties is not
    // counted among those the target is divided over.
    expectTheTargetSharedOverTheLiveCombinations(anchorScaledOverAnEmptyLayout(false));
}

TEST(TestProblemSpace, TheSampleKeepsAFormTiedToOneValueOfAnotherAxisAtItsShare)
{
    // The shape a stride through the product starves: form d0 admits one value of the axis a,
    // so its combinations are those where two digits of the index hold one value each. The
    // golden-ratio stride coprime to these 3136 (1941) ties d's digit to a's and held 1 d0
    // combination of the 24 due, as it held 1 scale_unset of the 56 due in sdpa_fwd's 23040.
    // The shipped declarations no longer have such a product, so this one pins the sampler:
    // every value of d keeps its due share less at most four standard deviations, at every seed.
    const auto metadata = metadataFor(R"({
      "schema_version": "1.0",
      "operation": "toy_tied_form",
      "parameters": {
        "a": { "type": "enum", "values": ["a0", "a1", "a2", "a3", "a4", "a5", "a6"] },
        "b": { "type": "enum", "values": ["b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7"] },
        "c": { "type": "enum", "values": ["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7"] },
        "d": { "type": "enum", "values": ["d0", "d1", "d2", "d3", "d4", "d5", "d6"] }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] }
    })");
    const auto live = [](const ProblemPoint& combination) {
        return std::get<std::string>(combination.at("d")) != "d0"
               || std::get<std::string>(combination.at("a")) == "a0";
    };

    size_t total = 0;
    const auto all = detail::categoricalCombinations(metadata.parameters, 0, 0, total);
    ASSERT_EQ(total, 3136U);
    std::vector<ProblemPoint> liveCombinations;
    std::copy_if(all.begin(), all.end(), std::back_inserter(liveCombinations), live);

    for(const uint64_t seed : {uint64_t{0}, uint64_t{1}, uint64_t{2}, uint64_t{3}})
    {
        size_t sampledTotal = 0;
        const auto sampled = detail::categoricalCombinations(
            metadata.parameters, ExplorationRequest{}.maxCombinations, seed, sampledTotal, live);
        ASSERT_EQ(sampled.size(), ExplorationRequest{}.maxCombinations) << "seed " << seed;
        expectEveryValueNearItsDueShare(
            liveCombinations, sampled, "d", "seed " + std::to_string(seed));
    }
}

TEST(TestProblemSpace, TheScatteredOrderIsABijectionOfTheProductUnderEverySeed)
{
    // Cycle-walked, the Feistel network visits each index of the product exactly once whatever
    // its size (an odd product, one past a power of two, the forward's product) and seed.
    for(const size_t total : {size_t{1}, size_t{2}, size_t{3}, size_t{1025}, SDPA_FWD_COMBINATIONS})
    {
        for(const uint64_t seed : {uint64_t{0}, uint64_t{1}, uint64_t{0xfeedULL}})
        {
            const detail::ScatteredOrder order(total, seed);
            std::vector<bool> visited(total, false);
            for(size_t step = 0; step < total; ++step)
            {
                const auto index = order(step);
                ASSERT_LT(index, total) << total << " seed " << seed;
                EXPECT_FALSE(visited[index]) << total << " seed " << seed << ": " << index;
                visited[index] = true;
            }
        }
    }
}

TEST(TestProblemSpace, AKeepOnACategoricalAxisNarrowsTheCombinationsBeforeTheBoundApplies)
{
    const auto metadata = test::shippedOperation("sdpa_fwd");
    const auto narrow = test::narrowSdpaFwdKeeps();

    size_t total = 0;
    auto combinations = detail::categoricalCombinations(
        metadata.parameters, ExplorationRequest{}.maxCombinations, 0, total, {}, narrow);
    EXPECT_EQ(total, 8U);
    ASSERT_EQ(combinations.size(), 8U) << "the bound is 1024, so every admitted one is explored";
    for(const auto& combination : combinations)
    {
        EXPECT_TRUE(keeps(narrow, combination)) << detail::describe(combination);
    }

    // The same parameter repeated widens its axis, as it widens the filter on points.
    auto widened = narrow;
    widened.push_back({"form", "padded"});
    combinations = detail::categoricalCombinations(
        metadata.parameters, ExplorationRequest{}.maxCombinations, 0, total, {}, widened);
    EXPECT_EQ(total, 16U);
    EXPECT_EQ(combinations.size(), 16U);

    // A clause on a numeric parameter leaves the categorical product alone; the oracle applies it.
    combinations = detail::categoricalCombinations(
        metadata.parameters, 0, 0, total, {}, {{"head_dim", "64"}});
    EXPECT_EQ(total, SDPA_FWD_COMBINATIONS);

    // A value the declaration does not hold admits nothing, and says so with a total of 0 rather
    // than sampling combinations that every point would then fail.
    combinations = detail::categoricalCombinations(metadata.parameters,
                                                   ExplorationRequest{}.maxCombinations,
                                                   0,
                                                   total,
                                                   {},
                                                   {{"form", "nope"}});
    EXPECT_EQ(total, 0U);
    EXPECT_TRUE(combinations.empty());
}

TEST(TestProblemSpace, EveryCombinationAShippedSdpaKeepAdmitsProducesProblemsPastTheBound)
{
    // The product is past the bound of 1024, and a sample of it drawn before the keep held
    // 16 problems from one combination of the 6 that can hold one.
    const auto metadata = test::shippedOperation("sdpa_fwd");
    ExplorationRequest request;
    request.keep = test::narrowSdpaFwdKeeps();
    request.pointsPerCombination = 8;
    request.budgetPerCombination = 2000;

    const auto corpus
        = exploreProblemSpace(metadata, request, test::admitsOnlyWhatKeepKeeps(request.keep));

    EXPECT_EQ(corpus.categoricalTotal, 8U);
    EXPECT_EQ(corpus.categoricalNotExplored, 0U);
    EXPECT_EQ(corpus.categoricalConstraintEmpty, 2U) << "counted though the product fits the bound";
    size_t live = 0;
    std::set<bool> causal;
    for(const auto& combination : corpus.combinations)
    {
        if(detail::excludedByCategoricals(metadata, combination.categorical))
        {
            EXPECT_TRUE(combination.problems.empty()) << detail::describe(combination.categorical);
            continue;
        }
        ++live;
        EXPECT_FALSE(combination.problems.empty()) << detail::describe(combination.categorical);
        causal.insert(std::get<bool>(combination.categorical.at("is_causal")));
    }
    EXPECT_EQ(live, 6U);
    EXPECT_EQ(causal, (std::set<bool>{false, true})) << "both masks are explored";

    // Narrowing by one more clause keeps exploring what is left rather than going empty.
    request.keep.push_back({"is_causal", "true"});
    const auto causalOnly
        = exploreProblemSpace(metadata, request, test::admitsOnlyWhatKeepKeeps(request.keep));
    EXPECT_EQ(causalOnly.categoricalTotal, 4U);
    EXPECT_GE(causalOnly.problems().size(), 4U * 4U);
    size_t withProblems = 0;
    for(const auto& combination : causalOnly.combinations)
    {
        withProblems += combination.problems.empty() ? 0 : 1;
    }
    EXPECT_EQ(withProblems, 4U);
    for(const auto& point : causalOnly.problems())
    {
        EXPECT_TRUE(std::get<bool>(point.at("is_causal")));
    }
}

TEST(TestProblemSpace, AKeepOnAnFp8DtypeReachesItsProblemsLikeAKeepOnALayout)
{
    // dtype is a categorical axis, so `--keep q.dtype=<v>` narrows the combinations before the
    // bound applies for each of the four fp8 encodings as for fp16, and every problem it finds
    // is of that encoding. Repeating the parameter widens the axis.
    const auto metadata = test::shippedOperation("sdpa_fwd");
    const auto* dtype = metadata.find("dtype");
    ASSERT_NE(dtype, nullptr);
    const std::string fp8 = "fp8_e4m3_fnuz";
    ASSERT_NE(std::find(dtype->values.begin(), dtype->values.end(), fp8), dtype->values.end());

    size_t everything = 0;
    detail::categoricalCombinations(metadata.parameters, 0, 0, everything);
    size_t total = 0;
    detail::categoricalCombinations(metadata.parameters, 0, 0, total, {}, {{"dtype", fp8}});
    EXPECT_EQ(total, everything / dtype->values.size()) << "one value of the declared dtypes";
    detail::categoricalCombinations(
        metadata.parameters, 0, 0, total, {}, {{"dtype", fp8}, {"dtype", "fp8_e5m2"}});
    EXPECT_EQ(total, 2U * everything / dtype->values.size());

    // The narrow keeps of the other facets with the dtype swapped: 8 combinations, 6 of them
    // able to hold a problem, all explored.
    auto keep = test::narrowSdpaFwdKeeps();
    for(auto& clause : keep)
    {
        if(clause.parameter == "dtype")
        {
            clause.value = fp8;
        }
    }
    ExplorationRequest request;
    request.keep = keep;
    request.pointsPerCombination = 8;
    request.budgetPerCombination = 2000;
    const auto corpus
        = exploreProblemSpace(metadata, request, test::admitsOnlyWhatKeepKeeps(request.keep));

    EXPECT_EQ(corpus.categoricalTotal, 8U);
    EXPECT_EQ(corpus.categoricalNotExplored, 0U);
    ASSERT_GE(corpus.problems().size(), 6U * 4U);
    for(const auto& point : corpus.problems())
    {
        EXPECT_EQ(std::get<std::string>(point.at("dtype")), fp8) << detail::describe(point);
    }
}

TEST(TestProblemSpace, AKeepEveryDeclaredConstraintEmptiesExploresNothingRatherThanFailing)
{
    // The ragged form is declared only with the token-major bshd and qkv_packed, so no
    // combination of these two keeps can hold a problem (nor can a non-FLOAT sink type outside
    // the sink form); the bound is low enough that the sample walks the product and finds none.
    const auto metadata = test::shippedOperation("sdpa_fwd");
    ExplorationRequest request;
    request.keep = {{"form", "ragged"}, {"layout", "bhsd"}};
    request.maxCombinations = 4;

    const auto corpus
        = exploreProblemSpace(metadata, request, test::admitsOnlyWhatKeepKeeps(request.keep));

    EXPECT_TRUE(corpus.problems().empty());
    // form and layout kept to one value each: 3628800 / (10 forms x 6 layouts).
    EXPECT_EQ(corpus.categoricalTotal, 60480U);
    EXPECT_EQ(corpus.categoricalConstraintEmpty, 60480U);
    EXPECT_EQ(corpus.categoricalNotExplored, 0U) << "none was left out: none could hold a problem";
    ASSERT_FALSE(corpus.skippedCombinations.empty());
    EXPECT_NE(corpus.skippedCombinations.front().find("empty under the declared constraints"),
              std::string::npos)
        << corpus.skippedCombinations.front();
}

TEST(TestProblemSpace, TheCombinationsTheBoundLeavesOutAreCountedAgainstTheKeptProduct)
{
    // The product is 8 and 2 of them are empty by the declaration, so the 4 the bound allows are
    // taken from the 6 that can hold a problem and 2 of those are left out.
    const auto metadata = test::shippedOperation("sdpa_fwd");
    ExplorationRequest request;
    request.keep = test::narrowSdpaFwdKeeps();
    request.maxCombinations = 4;
    request.pointsPerCombination = 2;
    request.budgetPerCombination = 500;

    const auto corpus
        = exploreProblemSpace(metadata, request, test::admitsOnlyWhatKeepKeeps(request.keep));

    EXPECT_EQ(corpus.categoricalTotal, 8U) << "the keep's product, not the declared one";
    EXPECT_EQ(corpus.categoricalConstraintEmpty, 2U);
    EXPECT_EQ(corpus.categoricalNotExplored, 2U)
        << "the combinations the constraints empty were never candidates";
    ASSERT_FALSE(corpus.skippedCombinations.empty());
    EXPECT_NE(corpus.skippedCombinations.front().find("2 of 6"), std::string::npos)
        << corpus.skippedCombinations.front();
}

TEST(TestProblemSpace, ACombinationTheConstraintsEmptyHasNoSizeWhetherOrNotAnythingIsWeighted)
{
    const auto metadata = metadataFor(R"({
      "schema_version": "1.0",
      "operation": "toy",
      "parameters": {
        "M":      { "type": "int64" },
        "layout": { "type": "enum", "values": ["a", "b", "c"] }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "createValidMatmulGraph", "source": "x.hpp",
                         "arguments": [] },
      "constraints": [ { "!=": ["$q.layout", "c"] } ]
    })");
    size_t total = 0;
    const auto combinations = detail::categoricalCombinations(metadata.parameters, 0, 0, total);
    ASSERT_EQ(combinations.size(), 3U);

    EXPECT_EQ(detail::combinationSizes(metadata, combinations),
              (std::vector<double>{1.0, 1.0, 0.0}));
}

/// The shipped attention declarations, whose constraints the forward and the backward share.
class TestShippedSdpaConstraints : public ::testing::TestWithParam<std::string>
{
};

TEST_P(TestShippedSdpaConstraints, KeepOnlyProblemsThatAreDistinctAndHaveKeys)
{
    const auto metadata = test::shippedOperation(GetParam());

    struct Candidate
    {
        int64_t seqlenQ = 2048;
        int64_t seqlenK = 2048;
        int64_t heads = 8;
        int64_t headsKv = 8;
        bool causal = true;
        std::string window = "none";
        std::string layout = "bshd";
        std::string alignment = "top_left";
        int64_t batch = 1;
        int64_t headDim = 64;
        std::string valueHeadDim = "same";
    };
    const auto admits = [&](const Candidate& c) {
        const ProblemPoint point{{"batch", c.batch},
                                 {"heads", c.heads},
                                 {"heads_kv", c.headsKv},
                                 {"seqlen_q", c.seqlenQ},
                                 {"seqlen_k", c.seqlenK},
                                 {"head_dim", c.headDim},
                                 {"value_head_dim", c.valueHeadDim},
                                 {"is_causal", c.causal},
                                 {"alignment", c.alignment},
                                 {"dtype", std::string("fp16")},
                                 {"layout", c.layout},
                                 {"window", c.window}};
        return detail::satisfiesConstraints(metadata,
                                            test::withDefaultCategoricals(metadata, point));
    };

    // Cross attention, causal or not: anchored top-left every query row keeps a key (the rows
    // past seqlen_k keep all of them). Anchored bottom-right the first seqlen_q - seqlen_k rows
    // keep none, so the anchor stays pinned to top_left there.
    EXPECT_TRUE(admits({4096, 77, 8, 8, false}));
    EXPECT_TRUE(admits({4096, 77, 8, 8, true}));
    EXPECT_FALSE(admits({4096, 77, 8, 8, true, "none", "bshd", "bottom_right"}));
    // The anchor is a distinct problem where the mask is causal or windowed and
    // seqlen_q < seqlen_k, and pinned to top_left everywhere else.
    EXPECT_TRUE(admits({128, 4096, 8, 8, true, "none", "bshd", "bottom_right"}));
    EXPECT_FALSE(admits({128, 4096, 8, 8, false, "none", "bshd", "bottom_right"}));
    // Extents of 1 make kv_bhsd the same graph as bhsd (seqlen_q 1, one head) or as bshd
    // (seqlen_k 1, one kv head), so it is not listed there.
    EXPECT_FALSE(admits({1, 4096, 1, 1, true, "none", "kv_bhsd"}));
    EXPECT_TRUE(admits({1, 4096, 8, 1, true, "none", "kv_bhsd"}));
    EXPECT_TRUE(admits({2, 4096, 1, 1, true, "none", "kv_bhsd"}));
    EXPECT_FALSE(admits({1, 1, 8, 1, false, "none", "kv_bhsd"}));
    EXPECT_TRUE(admits({1, 1, 8, 1, false, "none", "bhsd"}));
    // sbhd is bshd with one batch, or with one row in both sequences.
    EXPECT_FALSE(admits({2048, 2048, 8, 8, true, "none", "sbhd"}));
    EXPECT_TRUE(admits({2048, 2048, 8, 8, true, "none", "sbhd", "top_left", 2}));
    EXPECT_TRUE(admits({1, 4096, 8, 8, true, "none", "sbhd", "top_left", 2}));
    EXPECT_FALSE(admits({1, 1, 8, 8, false, "none", "sbhd", "top_left", 2}));
    // A fused QKV projection is self-attention.
    EXPECT_TRUE(admits({2048, 2048, 8, 8, true, "none", "qkv_packed"}));
    EXPECT_FALSE(admits({128, 4096, 8, 8, true, "none", "qkv_packed"}));
    // An MLA value head is 64 narrower than Q and K, at the widths DeepSeek's MLA has: 192/128,
    // and the absorbed 576/512 (a decode, and in the backward a converted decode's gradient).
    // The other widths the offset gives are no model's, and a V as wide as Q stays at 512.
    EXPECT_TRUE(admits({2048, 2048, 8, 8, true, "none", "bshd", "top_left", 1, 192, "mla"}));
    EXPECT_TRUE(admits({1, 4096, 128, 1, true, "none", "bshd", "top_left", 1, 576, "mla"}));
    EXPECT_FALSE(admits({2048, 2048, 8, 8, true, "none", "bshd", "top_left", 1, 128, "mla"}));
    EXPECT_FALSE(admits({2048, 2048, 8, 8, true, "none", "bshd", "top_left", 1, 129, "mla"}));
    EXPECT_FALSE(admits({2048, 2048, 8, 8, true, "none", "bshd", "top_left", 1, 256, "mla"}));
    EXPECT_TRUE(admits({2048, 2048, 8, 8, true, "none", "bshd", "top_left", 1, 512}));
    EXPECT_FALSE(admits({1, 4096, 128, 1, true, "none", "bshd", "top_left", 1, 576}));

    EXPECT_TRUE(admits({2048, 2048, 8, 8, true, "local_1024"}));
    // The frontend accepts a left bound under any mask.
    EXPECT_TRUE(admits({2048, 2048, 8, 8, false, "local_1024"}));
    // A window over more queries than keys: top-left, every row from seqlen_k + N - 1 on
    // keeps no key (90% of the rows at 2048 x 77, local_128), so the softmax is over nothing.
    EXPECT_FALSE(admits({2048, 77, 8, 8, false, "local_128"}));
    EXPECT_FALSE(admits({4096, 77, 8, 8, false, "local_4096"}));
    EXPECT_TRUE(admits({128, 4096, 8, 8, false, "local_128", "bshd", "bottom_right"}));
}

INSTANTIATE_TEST_SUITE_P(SdpaDeclarations,
                         TestShippedSdpaConstraints,
                         ::testing::Values("sdpa_fwd", "sdpa_bwd"));

TEST(TestProblemSpace, TheShippedSdpaFacetInteractionsRefuseWhatIsDegenerateAndAdmitTheRest)
{
    struct Candidate
    {
        std::string form = "plain";
        std::string layout = "bshd";
        std::string scale = "inv_sqrt_d";
        std::string window = "none";
        int64_t seqlenQ = 2048;
        int64_t seqlenK = 2048;
        bool causal = false;
    };
    const auto admitsFor = [](const std::string& operation, const Candidate& c) {
        const auto metadata = test::shippedOperation(operation);
        const ProblemPoint point{{"batch", int64_t{2}},
                                 {"heads", int64_t{8}},
                                 {"heads_kv", int64_t{2}},
                                 {"seqlen_q", c.seqlenQ},
                                 {"seqlen_k", c.seqlenK},
                                 {"head_dim", int64_t{64}},
                                 {"is_causal", c.causal},
                                 {"dtype", std::string("fp16")},
                                 {"form", c.form},
                                 {"layout", c.layout},
                                 {"scale", c.scale},
                                 {"window", c.window}};
        return detail::satisfiesConstraints(metadata,
                                            test::withDefaultCategoricals(metadata, point));
    };
    // The forms both directions build; the forward also builds paged (held to bshd below), the
    // backward dbias and dsink. alibi is held to a causal top-left mask, so it is checked apart.
    const auto formsOf = [](const std::string& operation) {
        std::vector<std::string> forms{"plain", "dropout", "padded", "ragged", "bias", "sink"};
        if(operation == "sdpa_bwd")
        {
            forms.emplace_back("dbias");
            forms.emplace_back("dsink");
        }
        return forms;
    };

    for(const std::string operation : {"sdpa_fwd", "sdpa_bwd"})
    {
        // A form that states no scale value (scale_unset), or passes it as a tensor
        // (scale_tensor), ignores the scale facet: three values would list one graph three times
        // (or three tensors that differ only in their default), so only inv_sqrt_d is declared.
        for(const std::string form : {"scale_unset", "scale_tensor"})
        {
            EXPECT_TRUE(admitsFor(operation, Candidate{form})) << operation << " " << form;
            EXPECT_FALSE(admitsFor(operation, Candidate{form, "bshd", "unit"}))
                << operation << " " << form;
            EXPECT_FALSE(admitsFor(operation, Candidate{form, "bshd", "jitter"}))
                << operation << " " << form;
        }
        // The forms that state the scale keep the whole facet, over every layout.
        for(const std::string form : {"plain", "dropout", "padded", "bias", "sink"})
        {
            for(const std::string scale : {"inv_sqrt_d", "unit", "jitter"})
            {
                for(const std::string layout : {"bshd", "bhsd", "kv_bhsd", "sbhd", "qkv_packed"})
                {
                    EXPECT_TRUE(admitsFor(operation, Candidate{form, layout, scale}))
                        << operation << " " << form << " " << layout << " " << scale;
                }
            }
        }

        // Ragged packs tokens through offset tensors whose multiplier is the token stride, so it
        // needs token-major strides: head-major or sequence-major Q, K or V would be addressed
        // as if one sequence's tokens were contiguous across heads.
        EXPECT_TRUE(admitsFor(operation, Candidate{"ragged", "bshd"})) << operation;
        EXPECT_TRUE(admitsFor(operation, Candidate{"ragged", "qkv_packed"})) << operation;
        EXPECT_FALSE(admitsFor(operation, Candidate{"ragged", "bhsd"})) << operation;
        EXPECT_FALSE(admitsFor(operation, Candidate{"ragged", "kv_bhsd"})) << operation;
        EXPECT_FALSE(admitsFor(operation, Candidate{"ragged", "sbhd"})) << operation;
        EXPECT_TRUE(admitsFor(operation, Candidate{"ragged", "bshd", "unit"})) << operation;
        EXPECT_TRUE(admitsFor(operation, Candidate{"ragged", "bshd", "jitter", "local_128"}))
            << operation;

        // Everything else crosses with a window and with the layouts, the frontend validators
        // and references stating nothing against it and an engine's matcher declining what it
        // does not serve (which the oracle filters): every form with every window, the
        // forward's local_512 and local_2048 included.
        std::vector<std::string> windows{"local_128", "local_1024", "local_4096"};
        if(operation == "sdpa_fwd")
        {
            windows.emplace_back("local_512");
            windows.emplace_back("local_2048");
        }
        for(const auto& form : formsOf(operation))
        {
            for(const auto& window : windows)
            {
                for(const bool causal : {true, false})
                {
                    EXPECT_TRUE(admitsFor(operation, Candidate{form, "bshd", "inv_sqrt_d", window}))
                        << operation << " " << form << " " << window;
                    if(form != "ragged")
                    {
                        EXPECT_TRUE(admitsFor(
                            operation, Candidate{form, "bhsd", "unit", window, 2048, 2048, causal}))
                            << operation << " " << form << " " << window << " causal " << causal;
                    }
                }
            }
        }

        // Cross attention (more queries than keys), causal or not, is never windowed, whatever
        // the form: the forms that carry per-batch lengths (padded, ragged) keep the same bounds.
        for(const auto& form : formsOf(operation))
        {
            for(const bool causal : {true, false})
            {
                EXPECT_TRUE(admitsFor(
                    operation, Candidate{form, "bshd", "inv_sqrt_d", "none", 4096, 77, causal}))
                    << operation << " " << form << " causal " << causal;
                EXPECT_FALSE(
                    admitsFor(operation,
                              Candidate{form, "bshd", "inv_sqrt_d", "local_128", 4096, 77, causal}))
                    << operation << " " << form << " causal " << causal;
            }
        }

        // ALiBi is defined causal and anchored top-left (SEM-021): the frontend accepts the
        // others, which no reference or engine computes. Under a window and over the layouts it
        // crosses freely.
        EXPECT_FALSE(admitsFor(operation, Candidate{"alibi"})) << operation;
        for(const std::string layout : {"bshd", "bhsd", "kv_bhsd", "sbhd", "qkv_packed"})
        {
            EXPECT_TRUE(admitsFor(
                operation, Candidate{"alibi", layout, "unit", "local_128", 2048, 2048, true}))
                << operation << " " << layout;
        }
        EXPECT_TRUE(
            admitsFor(operation, Candidate{"alibi", "bshd", "inv_sqrt_d", "none", 128, 4096, true}))
            << operation;
    }
    EXPECT_TRUE(admitsFor("sdpa_fwd",
                          Candidate{"sink", "bshd", "inv_sqrt_d", "local_128", 2048, 2048, true}));
    // A page is a run of tokens of vLLM's token-major cache, so paged is BSHD only, with any
    // window, scale and mask, decode or prefill.
    EXPECT_TRUE(admitsFor("sdpa_fwd", Candidate{"paged", "bshd", "jitter", "local_128", 1, 4097}));
    EXPECT_TRUE(
        admitsFor("sdpa_fwd", Candidate{"paged", "bshd", "unit", "none", 2048, 2048, true}));
    for(const std::string layout : {"bhsd", "kv_bhsd", "sbhd", "qkv_packed"})
    {
        EXPECT_FALSE(admitsFor("sdpa_fwd", Candidate{"paged", layout})) << layout;
    }
}

namespace
{

/// Two enums, one weighted 2:1:1, one not, over two numeric extents.
OperationMetadata weightedToy(const std::string& weights)
{
    return metadataFor(R"({
      "schema_version": "1.0",
      "operation": "toy",
      "parameters": {
        "M":      { "type": "int64" },
        "N":      { "type": "int64" },
        "layout": { "type": "enum", "values": ["a", "b", "c"])"
                       + weights + R"( },
        "dtype":  { "type": "enum", "values": ["fp32", "fp16"] }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "createValidMatmulGraph", "source": "x.hpp",
                         "arguments": [] }
    })");
}

double shareOf(const ProblemCorpus& corpus, const std::string& parameter, const std::string& value)
{
    size_t held = 0;
    const auto problems = corpus.problems();
    for(const auto& point : problems)
    {
        held += std::get<std::string>(point.at(parameter)) == value ? 1 : 0;
    }
    return static_cast<double>(held) / static_cast<double>(problems.size());
}

} // namespace

TEST(TestProblemSpace, AWeightedValueRealisesItsShareOfTheFirstPassAndOfTheGrownCorpus)
{
    const auto metadata = weightedToy(R"(, "weights": {"a": 2})");
    for(const int64_t target : {int64_t{0}, int64_t{600}})
    {
        ExplorationRequest request;
        request.pointsPerCombination = 40;
        request.corpusTarget = target;
        request.seed = 12;

        const auto corpus = exploreProblemSpace(metadata, request, ACCEPT_EVERYTHING);

        // 2:1:1 is 0.5, 0.25, 0.25; the other enum stays even.
        EXPECT_NEAR(shareOf(corpus, "layout", "a"), 0.5, 0.03) << "target " << target;
        EXPECT_NEAR(shareOf(corpus, "layout", "b"), 0.25, 0.03) << "target " << target;
        EXPECT_NEAR(shareOf(corpus, "layout", "c"), 0.25, 0.03) << "target " << target;
        EXPECT_NEAR(shareOf(corpus, "dtype", "fp32"), 0.5, 0.03) << "target " << target;
        if(target > 0)
        {
            EXPECT_GE(corpus.problems().size(), static_cast<size_t>(target));
        }
    }
}

TEST(TestProblemSpace, EqualWeightsAreNoWeightsInTheSharesAndTheFirstPassIsTheUnweightedMean)
{
    // Weights are relative: declaring every value equal must not move any value's share. It does
    // move the size of the first pass: the weighted axis splits pointsPerCombination for each
    // dtype combination (2 x 25) among its three values, where the unweighted search gives each
    // of the six combinations 25.
    for(const int64_t target : {int64_t{0}, int64_t{250}})
    {
        ExplorationRequest request;
        request.pointsPerCombination = 25;
        request.corpusTarget = target;
        request.seed = 13;

        const auto absent = exploreProblemSpace(weightedToy(""), request, ACCEPT_EVERYTHING);
        const auto equal = exploreProblemSpace(
            weightedToy(R"(, "weights": {"a": 3, "b": 3, "c": 3})"), request, ACCEPT_EVERYTHING);

        EXPECT_NEAR(shareOf(equal, "layout", "a"), shareOf(absent, "layout", "a"), 0.03);
        EXPECT_NEAR(shareOf(equal, "layout", "b"), shareOf(absent, "layout", "b"), 0.03);
        EXPECT_NEAR(shareOf(equal, "dtype", "fp32"), shareOf(absent, "dtype", "fp32"), 0.03);
        if(target == 0)
        {
            EXPECT_EQ(absent.problems().size(), size_t{150});
            EXPECT_EQ(equal.problems().size(), size_t{50});
        }
        else
        {
            // Growing splits the need exactly (as apportion splits it) where the unweighted
            // search rounds each share up, so the points differ.
            EXPECT_GE(equal.problems().size(), static_cast<size_t>(target));
        }
    }
}

TEST(TestProblemSpace, ApportionSplitsBySystematicSamplingAndSumsExactly)
{
    // 5 exactly for the heavy part; the two equal ones split the other 5 as 3 and 2, and which
    // gets the odd one is the tie-break's, not a fixed position.
    const auto split = detail::apportion(10, {2.0, 1.0, 1.0});
    EXPECT_EQ(split[0], 5);
    EXPECT_EQ(split[1] + split[2], 5);
    // A ceiling per part would give four here (1 each) and a rounding per part two or none.
    for(const int64_t total : {int64_t{1}, int64_t{3}, int64_t{7}, int64_t{50}, int64_t{1001}})
    {
        const auto parts = detail::apportion(total, {0.25, 0.75, 1.5, 0.25, 1.25});
        int64_t sum = 0;
        for(const auto part : parts)
        {
            sum += part;
        }
        EXPECT_EQ(sum, total);
    }
    EXPECT_EQ(detail::apportion(0, {1.0, 1.0}), (std::vector<int64_t>{0, 0}));

    // Every ideal below one: 300 over 864 parts of two sizes. A largest-remainder split gives
    // nearly all 300 units to the heavy parts; the light ones must keep their share of them.
    std::vector<double> sizes(864, 1.0);
    std::vector<uint64_t> keys(864);
    for(size_t i = 0; i < sizes.size(); ++i)
    {
        sizes[i] = i % 3 == 0 ? 2.0 : 0.5;
        keys[i] = detail::tieKey(3, i);
    }
    const auto spread = detail::apportion(300, sizes, keys);
    int64_t heavy = 0;
    int64_t all = 0;
    for(size_t i = 0; i < spread.size(); ++i)
    {
        all += spread[i];
        heavy += i % 3 == 0 ? spread[i] : 0;
    }
    EXPECT_EQ(all, 300);
    // The 288 heavy parts weigh 576 of 576 + 288 = 864: two thirds.
    EXPECT_NEAR(static_cast<double>(heavy) / 300.0, 2.0 / 3.0, 0.07);
}

TEST(TestProblemSpace, AWeightedValueKeepsItsShareAtASmallPointsPerCombination)
{
    // 0.75 of two points rounds to two, and 1.5 of two to three: a per-combination rounding
    // (and a per-combination ceiling when growing) puts every small value above its weight.
    // The split of the whole first pass (2 points for each of the two dtypes) by apportion
    // lands exactly on 2:1:1, and no combination is owed a point to spoil it.
    ExplorationRequest request;
    request.pointsPerCombination = 2;
    request.seed = 14;
    const auto corpus
        = exploreProblemSpace(weightedToy(R"(, "weights": {"a": 2})"), request, ACCEPT_EVERYTHING);
    // Exact for the heavy value; the two equal light ones split what is left, so one of them
    // may hold a point more than the other.
    EXPECT_NEAR(shareOf(corpus, "layout", "a"), 0.5, 0.01);
    EXPECT_NEAR(shareOf(corpus, "layout", "b") + shareOf(corpus, "layout", "c"), 0.5, 0.01);

    request.corpusTarget = 400;
    const auto grown
        = exploreProblemSpace(weightedToy(R"(, "weights": {"a": 2})"), request, ACCEPT_EVERYTHING);
    EXPECT_NEAR(shareOf(grown, "layout", "a"), 0.5, 0.03);
    EXPECT_NEAR(shareOf(grown, "layout", "b") + shareOf(grown, "layout", "c"), 0.5, 0.03);
}

namespace
{

/// Three equally weighted layouts over two extents and nothing else, so the first pass is
/// pointsPerCombination points split over three combinations.
OperationMetadata threeEqualLayouts()
{
    return metadataFor(R"({
      "schema_version": "1.0",
      "operation": "toy",
      "parameters": {
        "M":      { "type": "int64" },
        "N":      { "type": "int64" },
        "layout": { "type": "enum", "values": ["a", "b", "c"],
                    "weights": {"a": 1, "b": 1, "c": 1} }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "createValidMatmulGraph", "source": "x.hpp",
                         "arguments": [] }
    })");
}

/// Layout c admits every extent up to @p wideLimit; a and b admit only M = N = 1, so each is
/// exhausted by its first point.
ProblemOracle oneWideLayout(int64_t wideLimit)
{
    return [wideLimit](const ProblemPoint& point) {
        const auto m = std::get<int64_t>(point.at("M"));
        const auto n = std::get<int64_t>(point.at("N"));
        return std::get<std::string>(point.at("layout")) == "c" ? m <= wideLimit && n <= wideLimit
                                                                : m <= 1 && n <= 1;
    };
}

} // namespace

TEST(TestProblemSpace, TheFirstPassDrawsEveryDeclaredValueAndKeepsItsBudgetWhereItCan)
{
    ExplorationRequest request;
    request.seed = 15;
    size_t total = 0;
    const auto covered = [](const OperationMetadata& metadata,
                            const std::vector<ProblemPoint>& combinations,
                            const std::vector<int64_t>& targets,
                            const std::string& parameter) {
        std::set<std::string> values;
        for(size_t i = 0; i < combinations.size(); ++i)
        {
            if(targets[i] > 0)
            {
                values.insert(std::get<std::string>(combinations[i].at(parameter)));
            }
        }
        EXPECT_NE(metadata.find(parameter), nullptr);
        return values;
    };
    const auto sum = [](const std::vector<int64_t>& targets) {
        return std::accumulate(targets.begin(), targets.end(), int64_t{0});
    };

    // Layout a is a thousand times as common as b and c: their combinations' shares round to
    // nothing, yet each is drawn, with the points taken from layout a, not added to the budget
    // (10 points for each of the two dtypes).
    request.pointsPerCombination = 10;
    const auto skewed = weightedToy(R"(, "weights": {"a": 1000, "b": 1, "c": 1})");
    const auto skewedCombinations = detail::categoricalCombinations(skewed.parameters, 0, 0, total);
    const auto skewedTargets = detail::firstPassTargets(
        skewed, request, skewedCombinations, detail::combinationSizes(skewed, skewedCombinations));
    EXPECT_EQ(sum(skewedTargets), 20);
    EXPECT_EQ(covered(skewed, skewedCombinations, skewedTargets, "layout"),
              (std::set<std::string>{"a", "b", "c"}));
    EXPECT_EQ(covered(skewed, skewedCombinations, skewedTargets, "dtype"),
              (std::set<std::string>{"fp32", "fp16"}));

    // Three values and one point: none may give theirs up, so the first pass is the three owed.
    request.pointsPerCombination = 1;
    const auto three = threeEqualLayouts();
    const auto threeCombinations = detail::categoricalCombinations(three.parameters, 0, 0, total);
    const auto threeTargets = detail::firstPassTargets(
        three, request, threeCombinations, detail::combinationSizes(three, threeCombinations));
    EXPECT_EQ(threeTargets, std::vector<int64_t>(3, 1));

    // Nothing weighted: pointsPerCombination for each combination, as ever.
    const auto plain = weightedToy("");
    const auto plainCombinations = detail::categoricalCombinations(plain.parameters, 0, 0, total);
    request.pointsPerCombination = 9;
    EXPECT_EQ(
        detail::firstPassTargets(
            plain, request, plainCombinations, detail::combinationSizes(plain, plainCombinations)),
        std::vector<int64_t>(6, 9));
}

TEST(TestProblemSpace, ACombinationLeftWithoutAFirstPassPointStillGrowsToTheTarget)
{
    // Six combinations share 4 first-pass points (2 for each dtype), layout a taking nearly
    // all of them; b and c are drawn once each, so two combinations are left with none. They are
    // untried, not declined: growing toward a target well past the first pass reaches them, in
    // proportion to their weight.
    const auto metadata = weightedToy(R"(, "weights": {"a": 100, "b": 1, "c": 1})");
    for(uint64_t seed = 0; seed < 5; ++seed)
    {
        ExplorationRequest request;
        request.pointsPerCombination = 2;
        request.seed = seed;
        size_t total = 0;
        const auto combinations = detail::categoricalCombinations(metadata.parameters, 0, 0, total);
        const auto targets = detail::firstPassTargets(
            metadata, request, combinations, detail::combinationSizes(metadata, combinations));
        ASSERT_NE(std::count(targets.begin(), targets.end(), 0), 0) << "seed " << seed;

        request.corpusTarget = 2000;
        const auto corpus = exploreProblemSpace(metadata, request, ACCEPT_EVERYTHING);

        EXPECT_GE(corpus.problems().size(), 2000U) << "seed " << seed;
        EXPECT_TRUE(corpus.shortfall.empty()) << "seed " << seed;
        for(const auto& combination : corpus.combinations)
        {
            EXPECT_FALSE(combination.problems.empty())
                << "seed " << seed << ": " << detail::describe(combination.categorical);
        }
    }
}

TEST(TestProblemSpace, WeightedGrowthKeepsGoingWhenTheRoundsShareFallsOnExhaustedCombinations)
{
    // A round's need split by weight gives a unit to only some combinations: a need of one goes
    // to one of the three. When that one is exhausted it adds nothing and is spent, but the
    // others were never searched, so growth has to go on and reach layout c's points rather
    // than stop short of the target.
    for(uint64_t seed = 0; seed < 20; ++seed)
    {
        ExplorationRequest request;
        request.pointsPerCombination = 8;
        request.numericCeiling = 256;
        request.seed = seed;
        const auto firstPass = exploreProblemSpace(threeEqualLayouts(), request, oneWideLayout(256))
                                   .problems()
                                   .size();

        request.corpusTarget = static_cast<int64_t>(firstPass) + 1;
        const auto grown = exploreProblemSpace(threeEqualLayouts(), request, oneWideLayout(256));

        EXPECT_GE(grown.problems().size(), static_cast<size_t>(request.corpusTarget))
            << "seed " << seed;
        EXPECT_TRUE(grown.shortfall.empty()) << "seed " << seed;
    }
}

TEST(TestProblemSpace, WeightedGrowthStopsWhenEveryCombinationIsExhausted)
{
    // Each layout holds one point, so no target above three can be met. Growth must end with the
    // shortfall reported, having searched every combination rather than re-splitting a need
    // nobody can take.
    ExplorationRequest request;
    request.pointsPerCombination = 8;
    request.numericCeiling = 256;
    request.corpusTarget = 1000;
    request.seed = 3;

    const auto corpus = exploreProblemSpace(threeEqualLayouts(), request, oneWideLayout(1));

    EXPECT_EQ(corpus.problems().size(), 3U);
    ASSERT_EQ(corpus.shortfall.size(), 4U);
    for(size_t i = 1; i < corpus.shortfall.size(); ++i)
    {
        EXPECT_NE(corpus.shortfall[i].find("saturated"), std::string::npos) << corpus.shortfall[i];
    }
}

/// The shipped attention declarations, whose weighted facets and forms cross to thousands of
/// combinations.
class TestShippedFirstPass : public ::testing::TestWithParam<std::string>
{
};

TEST_P(TestShippedFirstPass, TheShippedSdpaDeclarationsKeepTheDefaultFirstPassNearItsUnweightedSize)
{
    // Weighted axes split a budget; they do not multiply it. The budget is pointsPerCombination
    // for each distinct live combination of the unweighted parameters (is_causal, alignment,
    // form, and for the backward dtype, for the forward generate_stats, bias_dtype and
    // bias_shape), not for each of the thousands of weighted combinations: crossing three weighted
    // axes (layout, scale, window) in would multiply it by their 108 value combinations in the
    // forward.
    const auto metadata = test::shippedOperation(GetParam());
    const ExplorationRequest request;
    size_t total = 0;
    const auto combinations = detail::categoricalCombinations(
        metadata.parameters,
        request.maxCombinations,
        request.seed,
        total,
        [&metadata](const ProblemPoint& combination) {
            return !detail::excludedByCategoricals(metadata, combination);
        });
    const auto sizes = detail::combinationSizes(metadata, combinations);
    const auto targets = detail::firstPassTargets(metadata, request, combinations, sizes);
    ASSERT_EQ(targets.size(), combinations.size());

    // U, counted here from the declaration: live combinations, projected onto the enumerable
    // parameters that have no weights.
    std::set<std::string> unweighted;
    int64_t live = 0;
    for(size_t i = 0; i < combinations.size(); ++i)
    {
        if(sizes[i] <= 0.0)
        {
            EXPECT_EQ(targets[i], 0) << detail::describe(combinations[i]);
            continue;
        }
        ++live;
        ProblemPoint projected;
        for(const auto& parameter : metadata.parameters)
        {
            if(parameter.weights.empty() && !parameter.enumerable().empty())
            {
                projected[parameter.name] = combinations[i].at(parameter.name);
            }
        }
        unweighted.insert(detail::describe(projected));
    }
    const auto distinct = static_cast<int64_t>(unweighted.size());
    ASSERT_GT(live, 0);
    ASSERT_GT(distinct, 0);

    int64_t sum = 0;
    for(const auto target : targets)
    {
        sum += target;
    }
    EXPECT_EQ(sum, request.pointsPerCombination * distinct);
    EXPECT_LT(sum * 4, request.pointsPerCombination * live)
        << "the weighted axes split the budget; one budget for each combination would be "
        << request.pointsPerCombination * live;

    // Every declared value that some live combination holds is drawn, weighted or not, and each
    // weighted value holds its declared share of the first pass.
    for(const auto& parameter : metadata.parameters)
    {
        const auto values = parameter.enumerable();
        for(size_t v = 0; v < values.size(); ++v)
        {
            int64_t held = 0;
            bool someLiveCombinationHoldsIt = false;
            for(size_t i = 0; i < combinations.size(); ++i)
            {
                if(combinations[i].at(parameter.name) == values[v])
                {
                    held += targets[i];
                    someLiveCombinationHoldsIt = someLiveCombinationHoldsIt || sizes[i] > 0.0;
                }
            }
            if(someLiveCombinationHoldsIt)
            {
                EXPECT_GE(held, 1) << GetParam() << " " << parameter.name << " value " << v;
            }
            if(!parameter.weights.empty())
            {
                const auto& value = parameter.values[v];
                EXPECT_NEAR(static_cast<double>(held) / static_cast<double>(sum),
                            parameter.relativeWeight(value)
                                / static_cast<double>(parameter.values.size()),
                            0.03)
                    << GetParam() << " " << parameter.name << "=" << value;
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(SdpaDeclarations,
                         TestShippedFirstPass,
                         ::testing::Values("sdpa_fwd", "sdpa_bwd"));

namespace
{

/// Twenty-four combinations (the values of `mode`) for a search on several threads. Against
/// the oracle of the test below, `served` is first admitted in the ninth and `late` fits only
/// two late ones, so the floor key changes while later runs are under way; `refused` sits
/// past what it serves, so its floor stays open over many combinations and closes a draw at a
/// time.
OperationMetadata twentyFourModes()
{
    return metadataFor(R"({
      "schema_version": "1.0",
      "operation": "toy",
      "parameters": {
        "M":    { "type": "int64" },
        "N":    { "type": "int64" },
        "mode": { "type": "enum", "values": ["a", "b", "c", "d", "e", "f", "g", "h",
                                             "i", "j", "k", "l", "m", "n", "o", "p",
                                             "q", "r", "s", "t", "u", "v", "w", "x"] }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "f", "source": "x.hpp", "arguments": [] },
      "constraints": [ { "<=": ["$q.N", "$q.M"] } ],
      "archetypes": [
        { "name": "served",  "values": { "M": [100, 200], "N": [100] } },
        { "name": "refused", "values": { "M": [3000, 3100, 3200, 3300, 3400, 3500],
                                         "N": [100, 200] } },
        { "name": "late",    "values": { "mode": ["s", "t"], "M": [500], "N": [20] } }],
      "neighbourhood": {
        "M": { "kind": "scale", "factors": [0.5, 1, 2] },
        "N": { "kind": "scale", "factors": [0.5, 1, 2] }
      },
      "mixture": { "archetypes": 0.3, "neighbourhood": 0.3, "exploration": 0.4 }
    })");
}

/// One oracle per search thread, each answering as @p serves does and checking the routing
/// exploreProblemSpace promises: each oracle is called only on its own thread. So no thread
/// calls two oracles, and while a thread that called one runs, no other thread calls it. A
/// thread's first call waits, briefly, until every oracle has a thread, so threads that share
/// an oracle overlap and are caught every time rather than by chance.
class RoutedOracles
{
public:
    RoutedOracles(size_t count, ProblemOracle serves)
        : _serves(std::move(serves))
        , _owners(count, 0)
        , _called(count, 0)
        , _caller(std::this_thread::get_id())
    {
        for(size_t index = 0; index < count; ++index)
        {
            oracles.emplace_back(
                [this, index](const ProblemPoint& point) { return ask(index, point); });
        }
    }

    std::vector<ProblemOracle> oracles;

    /// How the routing broke, if it did.
    std::vector<std::string> faults() const
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        return _faults;
    }

    /// How many of the oracles were called.
    size_t used() const
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        return static_cast<size_t>(std::count(_called.begin(), _called.end(), 1));
    }

private:
    /// The oracle this thread calls, given back when the thread ends.
    struct Owner
    {
        RoutedOracles* routes = nullptr;
        size_t index = 0;

        ~Owner()
        {
            if(routes != nullptr)
            {
                routes->leave(index);
            }
        }
    };

    bool ask(size_t index, const ProblemPoint& point)
    {
        thread_local Owner s_owner;
        if(std::this_thread::get_id() == _caller)
        {
            fault("oracle " + std::to_string(index) + " called on the calling thread");
        }
        else if(s_owner.routes == nullptr)
        {
            s_owner.routes = this;
            s_owner.index = index;
            arrive(index);
        }
        else if(s_owner.routes != this || s_owner.index != index)
        {
            fault("one thread called oracles " + std::to_string(s_owner.index) + " and "
                  + std::to_string(index));
        }
        return _serves(point);
    }

    void arrive(size_t index)
    {
        std::unique_lock<std::mutex> lock(_mutex);
        if(++_owners[index] > 1)
        {
            _faults.push_back("oracle " + std::to_string(index) + " called from two threads");
        }
        // Long while some oracle was never called (the first pass, where every thread gets a
        // combination), short after, where a round may have fewer searches than threads.
        const bool first = std::count(_called.begin(), _called.end(), 1)
                           < static_cast<std::ptrdiff_t>(_called.size());
        _called[index] = 1;
        ++_live;
        _changed.notify_all();
        _changed.wait_for(lock,
                          first ? std::chrono::milliseconds{2000} : std::chrono::milliseconds{20},
                          [this]() { return _live >= _owners.size() || !_faults.empty(); });
    }

    void leave(size_t index)
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        --_owners[index];
        --_live;
    }

    void fault(std::string what)
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        _faults.push_back(std::move(what));
        _changed.notify_all();
    }

    ProblemOracle _serves;
    mutable std::mutex _mutex;
    std::condition_variable _changed;
    std::vector<int> _owners;
    std::vector<char> _called;
    size_t _live = 0;
    std::vector<std::string> _faults;
    std::thread::id _caller;
};

/// @p count combinations (the values of `mode`) over one numeric extent, with no archetype.
OperationMetadata modes(size_t count)
{
    auto declaration = nlohmann::json::parse(R"({
      "schema_version": "1.0",
      "operation": "toy",
      "parameters": { "M": { "type": "int64" } },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "f", "source": "x.hpp", "arguments": [] }
    })");
    auto values = nlohmann::json::array();
    for(size_t value = 0; value < count; ++value)
    {
        values.push_back("m" + std::to_string(value));
    }
    declaration["parameters"]["mode"] = {{"type", "enum"}, {"values", values}};
    return metadataFor(declaration.dump());
}

/// Serves everything, taking about a millisecond over each combination's first query.
class AMillisecondACombination
{
public:
    bool operator()(const ProblemPoint& point)
    {
        bool first = false;
        {
            const std::lock_guard<std::mutex> lock(_mutex);
            first = _asked.insert(std::get<std::string>(point.at("mode"))).second;
        }
        if(first)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds{1});
        }
        return true;
    }

private:
    std::mutex _mutex;
    std::set<std::string> _asked;
};

} // namespace

TEST(TestProblemSpace, TheCorpusIsTheSameOnAnyNumberOfSearchThreads)
{
    // Combinations run ahead on other threads, under an archetype floor the ones before them
    // can still change; growth rounds search side by side. Each must reach exactly what one
    // thread does, in the same order, with the same account, asking each oracle on its own
    // thread only.
    const auto metadata = twentyFourModes();
    // A function of the point alone, as an engine's answer is. `x` serves nothing; `a` to `h`
    // serve a corner too small for their share, so growth spends them and splits the need
    // again over the rest in later rounds, and refuse the `served` archetype, which is first
    // admitted in `i`.
    const ProblemOracle serves = [](const ProblemPoint& point) {
        const auto m = std::get<int64_t>(point.at("M"));
        const auto n = std::get<int64_t>(point.at("N"));
        const auto& mode = std::get<std::string>(point.at("mode"));
        if(mode == "x")
        {
            return false;
        }
        if(mode < "i")
        {
            return m <= 8 && n <= 8;
        }
        return m < 3000 && m * n <= 20000;
    };
    const ProblemOracle held = [](const ProblemPoint& point) {
        return (std::get<int64_t>(point.at("M")) + std::get<int64_t>(point.at("N"))) % 16 == 0;
    };
    ExplorationRequest request;
    request.pointsPerCombination = 6;
    request.budgetPerCombination = 300;
    request.budgetGrowthLimit = 16;
    request.corpusTarget = 2000;
    request.anchorScaling = true;
    request.seed = 9;

    const auto alone = exploreProblemSpace(metadata, request, serves, held);
    ASSERT_GE(alone.problems().size(), 1500U) << "the growth the threads share did not run";
    for(const size_t threads : {3U, 8U})
    {
        const RoutedOracles routed(threads, serves);
        const auto spread = exploreProblemSpace(metadata, request, routed.oracles, held);
        EXPECT_TRUE(spread == alone) << threads << " threads: " << spread.problems().size()
                                     << " problems against " << alone.problems().size();
        EXPECT_EQ(routed.faults(), std::vector<std::string>{}) << threads << " threads";
        EXPECT_EQ(routed.used(), threads);
    }
}

TEST(TestProblemSpace, TheFirstPassReportsOnScheduleThoughCombinationsFinishFasterThanTheTick)
{
    // A combination finishes about every millisecond, a fifth of the tick, so the calling
    // thread is woken to commit one well within every tick; the reports still come each tick.
    constexpr size_t COMBINATIONS = 64;
    const auto metadata = modes(COMBINATIONS);
    ExplorationRequest request;
    request.pointsPerCombination = 1;
    request.budgetPerCombination = 8;
    request.progressTick = std::chrono::milliseconds{5};
    for(const size_t threads : {1U, 3U})
    {
        AMillisecondACombination slow;
        const std::vector<ProblemOracle> oracles(
            threads, [&slow](const ProblemPoint& point) { return slow(point); });
        const auto caller = std::this_thread::get_id();
        bool onCaller = true;
        std::vector<SearchProgress> reports;
        request.progress = [&](const SearchProgress& progress) {
            onCaller = onCaller && std::this_thread::get_id() == caller;
            reports.push_back(progress);
        };
        const auto corpus = exploreProblemSpace(metadata, request, oracles);
        ASSERT_EQ(corpus.combinations.size(), COMBINATIONS);
        EXPECT_TRUE(onCaller);
        ASSERT_GE(reports.size(), 2U) << threads << " threads";
        for(size_t report = 0; report < reports.size(); ++report)
        {
            const auto& progress = reports[report];
            EXPECT_EQ(progress.stage, "first pass");
            EXPECT_EQ(progress.unit, "combinations");
            EXPECT_EQ(progress.total, static_cast<int64_t>(COMBINATIONS));
            EXPECT_LE(progress.done, progress.total);
            if(report > 0)
            {
                EXPECT_GE(progress.done, reports[report - 1].done) << "report " << report;
                EXPECT_GE(progress.queries, reports[report - 1].queries) << "report " << report;
            }
        }
    }
}

TEST(TestProblemSpace, AProgressReportThatThrowsStopsTheSearchAndReachesTheCaller)
{
    // The report runs on the calling thread while the search threads run: they must be
    // stopped and joined, and the exception handed on, not the process ended.
    ExplorationRequest request;
    request.pointsPerCombination = 1;
    request.budgetPerCombination = 8;
    request.progressTick = std::chrono::milliseconds{1};
    request.progress = [](const SearchProgress&) { throw std::runtime_error("report failed"); };
    AMillisecondACombination slow;
    const std::vector<ProblemOracle> oracles(
        3, [&slow](const ProblemPoint& point) { return slow(point); });
    EXPECT_THROW(exploreProblemSpace(modes(64), request, oracles), std::runtime_error);
}

TEST(TestProblemSpace, NeighbourhoodQuotaIsSharedAcrossAnchorsInsteadOfStarvingConstrainedOnes)
{
    // Two anchors: one passes every perturbation (100%), the other passes only 1 of 10 steps
    // (10%). Under a single shared rejection loop the easy anchor takes ~91% of the neighbourhood;
    // per-anchor allocation gives each anchor its share before spilling unfillable budget.
    const auto metadata = metadataFor(R"({
      "schema_version": "1.1",
      "operation": "uneven_neighbourhood",
      "parameters": {
        "kind": { "type": "int64", "range": [1, 2] },
        "x":    { "type": "int64", "range": [1, 100] },
        "y":    { "type": "int64", "range": [1, 100] }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] },
      "constraints": [
        { "or": [ { "==": ["$q.kind", 1] }, { "==": [{ "%": ["$q.x", 10] }, 0] } ] }
      ],
      "archetypes": [
        { "name": "easy", "values": { "kind": [1], "x": [20], "y": [50] } },
        { "name": "hard", "values": { "kind": [2], "x": [20], "y": [50] } }
      ],
      "neighbourhood": {
        "x": { "kind": "multiple", "of": 1, "steps": [-4, -3, -2, -1, 0, 1, 2, 3, 4, 5] },
        "y": {
          "kind": "multiple",
          "of": 1,
          "steps": [
            -15, -14, -13, -12, -11, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1,
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
          ]
        }
      },
      "mixture": { "archetypes": 0.2, "neighbourhood": 0.6, "exploration": 0.2 }
    })");

    ExplorationRequest request;
    request.pointsPerCombination = 40;
    request.seed = 5;

    const auto corpus = exploreProblemSpace(metadata, request, ACCEPT_EVERYTHING);
    ASSERT_EQ(corpus.combinations.size(), 1U);
    const auto& combination = corpus.combinations.front();
    ASSERT_EQ(combination.fromNeighbourhood, 24);

    size_t easyNearby = 0;
    size_t hardNearby = 0;
    const auto start = static_cast<size_t>(combination.fromArchetypes);
    const auto end = start + static_cast<size_t>(combination.fromNeighbourhood);
    for(size_t i = start; i < end && i < combination.problems.size(); ++i)
    {
        const auto kind = std::get<int64_t>(combination.problems[i].at("kind"));
        easyNearby += kind == 1 ? 1U : 0U;
        hardNearby += kind == 2 ? 1U : 0U;
    }
    EXPECT_EQ(easyNearby + hardNearby, 24U);
    EXPECT_GE(hardNearby, 10U) << "constrained anchor was starved: easy=" << easyNearby
                               << " hard=" << hardNearby;
    EXPECT_LE(easyNearby, 14U) << "unconstrained anchor took an unfair share: easy=" << easyNearby
                               << " hard=" << hardNearby;

    // When the constrained anchor has zero feasible neighbours, its share spills to the other
    // anchor so the neighbourhood quota is still met.
    const ProblemOracle refuseHard = [](const ProblemPoint& point) {
        return std::get<int64_t>(point.at("kind")) == 1
               || (std::get<int64_t>(point.at("x")) == 20
                   && std::get<int64_t>(point.at("y")) == 50);
    };
    const auto spilled = exploreProblemSpace(metadata, request, refuseHard);
    ASSERT_EQ(spilled.combinations.size(), 1U);
    EXPECT_EQ(spilled.combinations.front().fromNeighbourhood, 24)
        << "unfillable anchor share should spill to productive anchors";
}

TEST(TestProblemSpace, NeighbourhoodSubAnchorQuotasRotateAndSpillAcrossMultipleAnchors)
{
    // 1. Sub-anchor quota (neighbourhoodQuota < anchorCount): 4 anchors across 12 combinations
    //    with pointsPerCombination = 10 (archetypeQuota = 4 via floor, neighbourhoodQuota = 2:
    //    baseShare = 0, extra = 2). startOffset must rotate across combinations so every anchor
    //    receives draws, and constrained anchors are not starved by extra slots falling through.
    const auto rotating = metadataFor(R"({
      "schema_version": "1.1",
      "operation": "sub_anchor_rotate",
      "parameters": {
        "mode": { "type": "enum", "values": ["m0", "m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8", "m9", "m10", "m11"] },
        "kind": { "type": "int64", "range": [1, 4] },
        "x":    { "type": "int64", "range": [1, 100] },
        "y":    { "type": "int64", "range": [1, 100] }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] },
      "constraints": [
        { "or": [ { "!=": ["$q.kind", 4] }, { "==": [{ "%": ["$q.x", 10] }, 0] } ] }
      ],
      "archetypes": [
        { "name": "a1", "values": { "kind": [1], "x": [20], "y": [50] } },
        { "name": "a2", "values": { "kind": [2], "x": [20], "y": [50] } },
        { "name": "a3", "values": { "kind": [3], "x": [20], "y": [50] } },
        { "name": "a4", "values": { "kind": [4], "x": [20], "y": [50] } }
      ],
      "neighbourhood": {
        "x": { "kind": "multiple", "of": 1, "steps": [-4, -3, -2, -1, 0, 1, 2, 3, 4, 5] },
        "y": { "kind": "multiple", "of": 1, "steps": [-10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10] }
      },
      "mixture": { "archetypes": 0.4, "neighbourhood": 0.2, "exploration": 0.4 }
    })");

    ExplorationRequest subReq;
    subReq.pointsPerCombination = 10; // archetypeQuota = 4, neighbourhoodQuota = 2 (< 4 anchors)
    subReq.seed = 9;
    const auto subCorpus = exploreProblemSpace(rotating, subReq, ACCEPT_EVERYTHING);
    ASSERT_EQ(subCorpus.combinations.size(), 12U);
    std::array<size_t, 5> kindCounts{};
    for(const auto& combination : subCorpus.combinations)
    {
        ASSERT_EQ(combination.fromArchetypes, 4);
        ASSERT_EQ(combination.fromNeighbourhood, 2);
        const auto start = static_cast<size_t>(combination.fromArchetypes);
        const auto end = start + static_cast<size_t>(combination.fromNeighbourhood);
        for(size_t i = start; i < end; ++i)
        {
            const auto kind
                = static_cast<size_t>(std::get<int64_t>(combination.problems[i].at("kind")));
            ++kindCounts[kind];
        }
    }
    for(size_t k = 1; k <= 4; ++k)
    {
        EXPECT_GE(kindCounts[k], 2U) << "sub-anchor quota rotation starved anchor kind=" << k;
    }

    // 2. Multi-anchor spill (active.size() == 2): 4 anchors with neighbourhoodQuota = 24
    //    (baseShare = 6 each). Anchor 1 has 0 feasible neighbours, anchor 2 has only 2, and
    //    anchors 3 and 4 are productive; partial draws from anchor 2 are retained and the 10
    //    unfillable draws spill across BOTH anchors 3 and 4 to meet the quota.
    const auto spillMeta = metadataFor(R"({
      "schema_version": "1.1",
      "operation": "multi_anchor_spill",
      "parameters": {
        "kind": { "type": "int64", "range": [1, 4] },
        "y":    { "type": "int64", "range": [1, 100] }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] },
      "archetypes": [
        { "name": "a1", "values": { "kind": [1], "y": [50] } },
        { "name": "a2", "values": { "kind": [2], "y": [50] } },
        { "name": "a3", "values": { "kind": [3], "y": [50] } },
        { "name": "a4", "values": { "kind": [4], "y": [50] } }
      ],
      "neighbourhood": {
        "y": {
          "kind": "multiple",
          "of": 1,
          "steps": [
            -15, -14, -13, -12, -11, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1,
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
          ]
        }
      },
      "mixture": { "archetypes": 0.2, "neighbourhood": 0.6, "exploration": 0.2 }
    })");
    ExplorationRequest spillReq;
    spillReq.pointsPerCombination = 40; // archetypeQuota = 8 (4 admitted), neighbourhoodQuota = 24
    spillReq.seed = 3;
    const ProblemOracle partialOracle = [](const ProblemPoint& point) {
        const auto kind = std::get<int64_t>(point.at("kind"));
        const auto y = std::get<int64_t>(point.at("y"));
        if(y == 50)
        {
            return true; // admit all 4 anchors
        }
        if(kind == 1)
        {
            return false; // 0 feasible neighbours
        }
        if(kind == 2)
        {
            return y == 51 || y == 52; // only 2 feasible neighbours
        }
        return true;
    };
    const auto spillCorpus = exploreProblemSpace(spillMeta, spillReq, partialOracle);
    ASSERT_EQ(spillCorpus.combinations.size(), 1U);
    const auto& spillComb = spillCorpus.combinations.front();
    ASSERT_EQ(spillComb.fromNeighbourhood, 24);
    std::array<size_t, 5> spillCounts{};
    const auto sStart = static_cast<size_t>(spillComb.fromArchetypes);
    const auto sEnd = sStart + static_cast<size_t>(spillComb.fromNeighbourhood);
    for(size_t i = sStart; i < sEnd; ++i)
    {
        const auto kind = static_cast<size_t>(std::get<int64_t>(spillComb.problems[i].at("kind")));
        ++spillCounts[kind];
    }
    EXPECT_EQ(spillCounts[1], 0U);
    EXPECT_EQ(spillCounts[2], 2U);
    EXPECT_GE(spillCounts[3], 9U);
    EXPECT_GE(spillCounts[4], 9U);
    EXPECT_EQ(spillCounts[3] + spillCounts[4], 22U);

    // 3. Fixed-order combination-0 rotation across seeds (kills startOffset = 0) and post-floor
    //    even-archetype parity balance (kills reusing firstArchetype's tieKey for startOffset):
    //    with 4 archetypes and neighbourhoodQuota = 1, combination 0 always fills anchored in
    //    fixed declaration order [1, 2, 3, 4], so varying seed must visit every anchor; and on
    //    post-floor combinations (index >= 1), both even (1, 3) and odd (2, 4) archetypes must
    //    receive neighbourhood draws.
    const auto parityMeta = metadataFor(R"({
      "schema_version": "1.1",
      "operation": "sub_anchor_parity",
      "parameters": {
        "mode": { "type": "enum", "values": [
          "m0","m1","m2","m3","m4","m5","m6","m7","m8","m9",
          "m10","m11","m12","m13","m14","m15","m16","m17","m18","m19"
        ] },
        "kind": { "type": "int64", "range": [1, 4] },
        "y":    { "type": "int64", "range": [1, 100] }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] },
      "archetypes": [
        { "name": "a1", "values": { "kind": [1], "y": [50] } },
        { "name": "a2", "values": { "kind": [2], "y": [50] } },
        { "name": "a3", "values": { "kind": [3], "y": [50] } },
        { "name": "a4", "values": { "kind": [4], "y": [50] } }
      ],
      "neighbourhood": {
        "y": { "kind": "multiple", "of": 1, "steps": [-3, -2, -1, 1, 2, 3] }
      },
      "mixture": { "archetypes": 0.4, "neighbourhood": 0.1, "exploration": 0.5 }
    })");
    std::array<size_t, 5> comb0Kinds{};
    size_t postFloorEven = 0;
    size_t postFloorOdd = 0;
    for(uint64_t seed = 0; seed < 24; ++seed)
    {
        ExplorationRequest pReq;
        pReq.pointsPerCombination = 10; // archetypeQuota = 4, neighbourhoodQuota = 1
        pReq.seed = seed;
        const auto pCorpus = exploreProblemSpace(parityMeta, pReq, ACCEPT_EVERYTHING);
        ASSERT_EQ(pCorpus.combinations.size(), 20U);
        const auto& c0 = pCorpus.combinations[0];
        ASSERT_EQ(c0.fromArchetypes, 4);
        ASSERT_EQ(c0.fromNeighbourhood, 1);
        ++comb0Kinds[static_cast<size_t>(std::get<int64_t>(c0.problems[4].at("kind")))];
        if(seed == 0)
        {
            for(size_t ci = 1; ci < pCorpus.combinations.size(); ++ci)
            {
                const auto& comb = pCorpus.combinations[ci];
                ASSERT_EQ(comb.fromArchetypes, 4);
                ASSERT_EQ(comb.fromNeighbourhood, 1);
                const auto kind = std::get<int64_t>(comb.problems[4].at("kind"));
                postFloorEven += (kind == 1 || kind == 3) ? 1U : 0U;
                postFloorOdd += (kind == 2 || kind == 4) ? 1U : 0U;
            }
        }
    }
    for(size_t k = 1; k <= 4; ++k)
    {
        EXPECT_GE(comb0Kinds[k], 1U)
            << "combination-0 startOffset never rotated to anchor kind=" << k;
    }
    EXPECT_GE(postFloorEven, 4U) << "post-floor even archetypes starved";
    EXPECT_GE(postFloorOdd, 4U)
        << "post-floor odd archetypes starved (startOffset parity collapse)";

    // 4. Sub-anchor spill priority (extra > 0): with 4 anchors and neighbourhoodQuota = 2
    //    (baseShare = 0, extra = 2), exhausting one of the two pass-1 anchors must spill its
    //    slot to an untouched (0-share) anchor rather than giving a 2nd draw to the other
    //    already-served anchor.
    ExplorationRequest subSpillReq;
    subSpillReq.pointsPerCombination = 10; // archetypeQuota = 4, neighbourhoodQuota = 2
    subSpillReq.seed = 0;
    const auto subSpillMeta = metadataFor(R"({
      "schema_version": "1.1",
      "operation": "sub_anchor_spill_order",
      "parameters": {
        "kind": { "type": "int64", "range": [1, 4] },
        "y":    { "type": "int64", "range": [1, 100] }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] },
      "archetypes": [
        { "name": "a1", "values": { "kind": [1], "y": [50] } },
        { "name": "a2", "values": { "kind": [2], "y": [50] } },
        { "name": "a3", "values": { "kind": [3], "y": [50] } },
        { "name": "a4", "values": { "kind": [4], "y": [50] } }
      ],
      "neighbourhood": {
        "y": { "kind": "multiple", "of": 1, "steps": [-3, -2, -1, 1, 2, 3] }
      },
      "mixture": { "archetypes": 0.4, "neighbourhood": 0.2, "exploration": 0.4 }
    })");
    // Refuse neighbours for whichever anchor is at startOffset (combination 0 fills [1,2,3,4]).
    const auto baselineSub = exploreProblemSpace(subSpillMeta, subSpillReq, ACCEPT_EVERYTHING);
    ASSERT_EQ(baselineSub.combinations.size(), 1U);
    ASSERT_EQ(baselineSub.combinations[0].fromNeighbourhood, 2);
    const auto firstServedKind
        = std::get<int64_t>(baselineSub.combinations[0].problems[4].at("kind"));
    const ProblemOracle refuseFirst = [firstServedKind](const ProblemPoint& point) {
        return std::get<int64_t>(point.at("y")) == 50
               || std::get<int64_t>(point.at("kind")) != firstServedKind;
    };
    const auto subSpilled = exploreProblemSpace(subSpillMeta, subSpillReq, refuseFirst);
    ASSERT_EQ(subSpilled.combinations.size(), 1U);
    const auto& subSpillComb = subSpilled.combinations[0];
    ASSERT_EQ(subSpillComb.fromNeighbourhood, 2);
    const auto spilledKind0 = std::get<int64_t>(subSpillComb.problems[4].at("kind"));
    const auto spilledKind1 = std::get<int64_t>(subSpillComb.problems[5].at("kind"));
    EXPECT_NE(spilledKind0, spilledKind1)
        << "spilled sub-anchor slot went to already-served anchor instead of an untouched anchor";
}

} // namespace hipdnn_corpus_gen
