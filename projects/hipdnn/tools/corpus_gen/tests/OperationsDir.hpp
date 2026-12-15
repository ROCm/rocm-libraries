// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <gtest/gtest.h>

#include <hipdnn_corpus_gen/OperationMetadata.hpp>
#include <hipdnn_corpus_gen/PointFilter.hpp>
#include <hipdnn_corpus_gen/ProblemSpace.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hipdnn_corpus_gen::test
{

/// The shipped operation declarations, staged with the test data at the same offset from
/// the test binary in the build and install trees, so an installed run reads its own copy
/// rather than the source tree, which an artifact-only test runner does not have.
inline std::string operationsDir()
{
    return (hipdnn_data_sdk::utilities::getCurrentExecutableDirectory() / HIPDNN_TEST_DATA_RELDIR
            / HIPDNN_CORPUS_GEN_OPERATIONS_SUBDIR)
        .string();
}

/// The shipped declaration of @p operation, parsed as the generator parses it. A file that is
/// missing or does not load fails the calling test and yields an empty declaration.
inline OperationMetadata shippedOperation(const std::string& operation)
{
    const auto path = operationsDir() + "/" + operation + ".opmeta.json";
    std::ifstream file(path);
    EXPECT_TRUE(file.is_open()) << path;
    const auto parsed = parseOperationMetadata(nlohmann::json::parse(file));
    EXPECT_TRUE(parsed.ok()) << (parsed.errors.empty() ? "" : parsed.errors.front());
    return parsed.metadata.value_or(OperationMetadata{});
}

/// The operation names of every shipped declaration, sorted, for a test parameterized over them.
inline std::vector<std::string> shippedOperationNames()
{
    constexpr std::string_view SUFFIX = ".opmeta.json";
    std::vector<std::string> names;
    for(const auto& file : std::filesystem::directory_iterator(operationsDir()))
    {
        const auto name = file.path().filename().string();
        if(name.size() > SUFFIX.size()
           && name.compare(name.size() - SUFFIX.size(), SUFFIX.size(), SUFFIX) == 0)
        {
            names.push_back(name.substr(0, name.size() - SUFFIX.size()));
        }
    }
    std::sort(names.begin(), names.end());
    return names;
}

/// @p point with every enum and bool parameter of @p metadata that it does not bind bound to the
/// operation's own default: its `model_shape_defaults` entry, else the first value of an enum
/// and false for a bool. A test names the facets it is about and leaves the rest to the
/// declaration, so a parameter the declaration gains needs no edit in it. Numeric parameters are
/// the caller's.
inline ProblemPoint withDefaultCategoricals(const OperationMetadata& metadata, ProblemPoint point)
{
    for(const auto& parameter : metadata.parameters)
    {
        if(point.count(parameter.name) != 0)
        {
            continue;
        }
        const auto declared = metadata.modelShapeDefaults.find(parameter.name);
        if(declared != metadata.modelShapeDefaults.end())
        {
            point[parameter.name] = declared->second;
        }
        else if(parameter.type == ParameterType::ENUM)
        {
            point[parameter.name] = parameter.values.front();
        }
        else if(parameter.type == ParameterType::BOOL)
        {
            point[parameter.name] = false;
        }
    }
    return point;
}

/// A 2-D convolution, 8 -> 16 channels on 56x56 with a 3x3 filter padded to "same", in fp16,
/// every other categorical at @p metadata's default (withDefaultCategoricals); @p overrides
/// replaces any of it. Read by every shipped convolution declaration, whose parameters agree.
inline ProblemPoint convolutionPoint(const OperationMetadata& metadata,
                                     const ProblemPoint& overrides)
{
    ProblemPoint point{{"N", int64_t{2}},
                       {"C", int64_t{8}},
                       {"K", int64_t{16}},
                       {"groups", int64_t{1}},
                       {"H", int64_t{56}},
                       {"W", int64_t{56}},
                       {"R", int64_t{3}},
                       {"S", int64_t{3}},
                       {"pad_h", int64_t{1}},
                       {"pad_w", int64_t{1}},
                       {"stride_h", int64_t{1}},
                       {"stride_w", int64_t{1}},
                       {"dilation_h", int64_t{1}},
                       {"dilation_w", int64_t{1}},
                       {"D", int64_t{1}},
                       {"T", int64_t{1}},
                       {"pad_d", int64_t{0}},
                       {"stride_d", int64_t{1}},
                       {"dilation_d", int64_t{1}},
                       {"spatial", std::string("2d")},
                       {"layout", std::string("channels_first")},
                       {"dtype", std::string("fp16")}};
    for(const auto& [name, value] : overrides)
    {
        point[name] = value;
    }
    return withDefaultCategoricals(metadata, std::move(point));
}

/// The facets a narrow `--keep` names on the shipped forward: one value of each of form, layout,
/// scale, window, dtype, value_head_dim, sink_dtype, bias_dtype and bias_shape, which leaves
/// is_causal x alignment x generate_stats (8 combinations, 6 of them able to hold a problem) of
/// the forward's product.
inline std::vector<KeepClause> narrowSdpaFwdKeeps()
{
    return {{"form", "plain"},
            {"layout", "bshd"},
            {"scale", "inv_sqrt_d"},
            {"window", "none"},
            {"dtype", "fp16"},
            {"value_head_dim", "same"},
            {"sink_dtype", "fp32"},
            {"bias_dtype", "same"},
            {"bias_shape", "plane"}};
}

/// What the tool's search admits for a keep: only the points the clauses keep. @p keep must
/// outlive the oracle.
inline std::function<bool(const ProblemPoint&)>
    admitsOnlyWhatKeepKeeps(const std::vector<KeepClause>& keep)
{
    return [&keep](const ProblemPoint& point) { return keeps(keep, point); };
}

/// The categorical products of the shipped SDPA declarations; a form or facet the declaration
/// gains changes them here, in the CLI pin (CMakeLists.txt) and in corpus-facets.md.
inline constexpr size_t SDPA_FWD_COMBINATIONS = 3628800;
inline constexpr size_t SDPA_BWD_COMBINATIONS = 47520;

/// The budget the shipped attention declarations' focused searches run under: 600 proposals for
/// each combination, doubled up to 4 times, and 20 first-pass points for each.
inline ExplorationRequest focusedSearchRequest(uint64_t seed)
{
    ExplorationRequest request;
    request.budgetPerCombination = 600;
    request.budgetGrowthLimit = 4;
    request.pointsPerCombination = 20;
    request.seed = seed;
    return request;
}

/// A first pass of @p points per combination under @p seed, searched by a short walk: about a
/// tenth of the default walk's cost, which spent 12-15 s a case on the shipped convolution and
/// over 70 s on every declaration's. The sweeps over shipped declarations judge what the
/// anchored draws and the declared mixture make of a corpus, which come before the walk and
/// do not depend on it; a short walk still fills each combination's exploration share.
inline ExplorationRequest shortWalk(int64_t points, uint64_t seed)
{
    ExplorationRequest request;
    request.pointsPerCombination = points;
    request.seed = seed;
    request.budgetPerCombination = 400;
    request.probeBudget = 400;
    request.restarts = 2;
    request.stepsPerStart = 40;
    request.maxSkeleton = 32;
    return request;
}

/// Each value of @p axis holds at least its due share of @p sampled less four standard
/// deviations (never below 0). Its due share is the share it has of @p liveCombinations, the
/// combinations that can hold a problem, times n = sampled.size(). A standard deviation is that
/// of drawing n of N = liveCombinations.size() without replacement: sqrt(n * p * (1 - p) *
/// (N - n) / (N - 1)), with p = K / N for a value of K live combinations.
///
/// A fixed fraction of the due share is a different number of deviations for each value. Half of
/// it, the old floor, sat only 2.2 deviations below the mean of the ragged form (about 1% chance
/// per seed), so a later change to a value set could fail it by luck. Four deviations fail about
/// once in 30000 draws. They still catch a stride through the product that ties some digits of
/// the index together and starves a value its constraints tie to one value of another axis (1
/// held where 24 were due).
inline void expectEveryValueNearItsDueShare(const std::vector<ProblemPoint>& liveCombinations,
                                            const std::vector<ProblemPoint>& sampled,
                                            const std::string& axis,
                                            const std::string& context)
{
    std::map<std::string, double> live;
    for(const auto& combination : liveCombinations)
    {
        live[std::get<std::string>(combination.at(axis))] += 1.0;
    }
    std::map<std::string, double> held;
    for(const auto& combination : sampled)
    {
        held[std::get<std::string>(combination.at(axis))] += 1.0;
    }
    const auto population = static_cast<double>(liveCombinations.size());
    const auto drawn = static_cast<double>(sampled.size());
    for(const auto& [value, count] : live)
    {
        const auto share = count / population;
        const auto due = share * drawn;
        double spread = 0.0;
        if(population > 1.0)
        {
            spread = std::sqrt(drawn * share * (1.0 - share) * std::max(0.0, population - drawn)
                               / (population - 1.0));
        }
        const auto lowest = std::max(0.0, due - 4.0 * spread);
        EXPECT_GE(held[value], lowest)
            << context << " " << axis << "=" << value << ": " << held[value] << " of " << due
            << " due (at least " << lowest << ", four standard deviations of " << spread
            << " below)";
    }
}

} // namespace hipdnn_corpus_gen::test
