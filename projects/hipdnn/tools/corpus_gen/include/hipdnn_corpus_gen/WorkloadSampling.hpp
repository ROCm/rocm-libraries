// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn_corpus_gen/DeterministicRandom.hpp>
#include <hipdnn_corpus_gen/FeasibleShapeSet.hpp>
#include <hipdnn_corpus_gen/OperationMetadata.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <vector>

/// @file WorkloadSampling.hpp
/// @brief Drawing problems that look like workloads, from declared anchors (§5.2, §12.2).
///
/// Archetypes are values recorded from real networks: a draw takes each parameter from its own
/// list, and a `$q.<other>` value copies another parameter's draw, which is how an archetype
/// keeps two parameters equal. Neighbourhoods say how each parameter may move away from an
/// anchor.
namespace hipdnn_corpus_gen
{
namespace detail
{

/// A parameter's floor: its declared range's lower bound, or 1 when undeclared (a zero extent
/// makes an empty tensor). A declared zero floor, e.g. padding, is honoured.
inline int64_t parameterFloor(const Parameter& parameter)
{
    if(parameter.range.has_value())
    {
        return std::max<int64_t>(parameter.range->first, 0);
    }
    return 1;
}

/// Clamps @p value into whatever @p parameter declares, leaving an undeclared side alone, and
/// moves it to the parameter's step (Parameter::step).
inline int64_t clampToRange(const Parameter& parameter, int64_t value)
{
    const auto low = parameterFloor(parameter);
    // An undeclared ceiling is stored as int64 max, so this is a no-op there.
    const auto high = parameter.range.has_value() ? parameter.range->second
                                                  : std::numeric_limits<int64_t>::max();
    return snapToStep(std::clamp(value, low, high), parameter.step, low, high);
}

/// Reads @p point's value for @p name as an integer, or nullopt if it is not numeric.
inline std::optional<int64_t> integerAt(const ProblemPoint& point, const std::string& name)
{
    const auto found = point.find(name);
    if(found == point.end())
    {
        return std::nullopt;
    }
    if(const auto* held = std::get_if<int64_t>(&found->second))
    {
        return *held;
    }
    if(const auto* held = std::get_if<double>(&found->second))
    {
        return static_cast<int64_t>(std::llround(*held));
    }
    return std::nullopt;
}

/// Converts one declared archetype value to a parameter value, following `$q.<other>` against
/// what has already been drawn.
///
/// Returns nullopt when a reference names something not yet drawn; draw order should prevent
/// that, so fail the draw rather than substitute a floor.
inline std::optional<ParameterValue> archetypeValue(const nlohmann::json& declared,
                                                    const ProblemPoint& drawnSoFar)
{
    if(declared.is_string())
    {
        const auto referenced = queryReference(declared.get<std::string>());
        if(!referenced.empty())
        {
            const auto found = drawnSoFar.find(referenced);
            if(found == drawnSoFar.end())
            {
                return std::nullopt;
            }
            return found->second;
        }
        return ParameterValue{declared.get<std::string>()};
    }
    if(declared.is_boolean())
    {
        return ParameterValue{declared.get<bool>()};
    }
    if(declared.is_number_integer())
    {
        return ParameterValue{declared.get<int64_t>()};
    }
    if(declared.is_number())
    {
        return ParameterValue{declared.get<double>()};
    }
    return std::nullopt;
}

/// @brief Draws one problem point from @p archetype, honouring an already-fixed @p categorical.
///
/// Returns nullopt when the archetype contradicts @p categorical (no recorded workload for that
/// combination); the caller should fall back to exploration. A numeric parameter the archetype
/// does not set takes its floor rather than an invented value.
inline std::optional<ProblemPoint> drawFromArchetype(const OperationMetadata& metadata,
                                                     const Archetype& archetype,
                                                     const ProblemPoint& categorical,
                                                     std::mt19937_64& rng)
{
    ProblemPoint point;

    // Referents first (Archetype::drawOrder), so `$q.<other>` sees its referent already drawn.
    for(const auto index : archetype.drawOrder)
    {
        const auto& parameter = metadata.parameters.at(index);
        const auto fixed = categorical.find(parameter.name);
        const auto declared = archetype.values.find(parameter.name);

        if(declared == archetype.values.end())
        {
            if(fixed != categorical.end())
            {
                point[parameter.name] = fixed->second;
            }
            else if(parameter.type == ParameterType::INT64
                    || parameter.type == ParameterType::FLOAT64)
            {
                point[parameter.name] = parameterFloor(parameter);
            }
            else
            {
                return std::nullopt; // categorical, unfixed and unset: no point to draw
            }
            continue;
        }

        auto value = archetypeValue(declared->second.at(uniformIndex(rng, declared->second.size())),
                                    point);
        if(!value.has_value())
        {
            return std::nullopt;
        }

        if(fixed != categorical.end())
        {
            // The combination is already committed to a value; an archetype that wants a
            // different one simply does not describe this combination.
            if(!(*value == fixed->second))
            {
                return std::nullopt;
            }
            *value = fixed->second;
        }
        point[parameter.name] = *value;
    }
    return point;
}

/// Whether @p value is listed in @p hood.hold.
inline bool isHeldValue(const Neighbourhood& hood, int64_t value)
{
    return std::find(hood.hold.begin(), hood.hold.end(), value) != hood.hold.end();
}

/// Whether `follower` actively mirrors `followed` on @p anchor.
inline bool mirrorsOnAnchor(const Neighbourhood& followerHood,
                            const ProblemPoint& anchor,
                            const std::string& followed)
{
    if(followerHood.kind != Neighbourhood::Kind::MIRROR || followerHood.mirrors != followed)
    {
        return false;
    }
    const auto followerVal = integerAt(anchor, followerHood.parameter);
    const auto followedVal = integerAt(anchor, followed);
    if(!followerVal.has_value() || !followedVal.has_value()
       || isHeldValue(followerHood, *followerVal))
    {
        return false;
    }
    return !followerHood.whenEqual || *followerVal == *followedVal;
}

/// Least common multiple of two positive integers, or nullopt on overflow.
inline std::optional<int64_t> safeLcm(int64_t a, int64_t b)
{
    if(a <= 0 || b <= 1)
    {
        return a;
    }
    const auto g = std::gcd(a, b);
    const auto scaled = a / g;
    if(scaled > std::numeric_limits<int64_t>::max() / b)
    {
        return std::nullopt;
    }
    return scaled * b;
}

/// One numeric parameter moved within its declared neighbourhood.
///
/// A MIRROR keeps the anchor's own proportion to the parameter it follows and spreads it by
/// one of the declared ratios: a decode anchor (seqlen_q 1, seqlen_k 4096) stays a decode
/// shape when seqlen_q moves.
inline int64_t perturbOne(const Parameter& parameter,
                          const Neighbourhood& hood,
                          int64_t base,
                          const ProblemPoint& anchor,
                          const ProblemPoint& drawnSoFar,
                          std::mt19937_64& rng,
                          bool alignToMirrorsThis = false)
{
    const auto choose = [&rng](size_t count) { return uniformIndex(rng, count); };

    switch(hood.kind)
    {
    case Neighbourhood::Kind::SCALE:
    {
        const auto factor = hood.factors.at(choose(hood.factors.size()));
        return clampToRange(parameter,
                            static_cast<int64_t>(std::llround(static_cast<double>(base) * factor)));
    }
    case Neighbourhood::Kind::MULTIPLE:
    {
        const auto anchorAlign = (!hood.alignTo.empty() && !alignToMirrorsThis)
                                     ? integerAt(anchor, hood.alignTo)
                                     : std::nullopt;
        const auto drawnAlign = (!hood.alignTo.empty() && !alignToMirrorsThis)
                                    ? integerAt(drawnSoFar, hood.alignTo)
                                    : std::nullopt;
        const auto alignVal = drawnAlign.has_value() ? drawnAlign : anchorAlign;
        if(hood.tieWhenEqual && anchorAlign.has_value() && *anchorAlign > 1 && base == *anchorAlign
           && alignVal.has_value() && *alignVal > 1)
        {
            return clampToRange(parameter, *alignVal);
        }

        // A value below the base alignment is left alone: it is a distinguished small value (e.g.
        // C=3 for an image input), not a misaligned one, and rounding it up would lose it.
        if(base < hood.of)
        {
            return clampToRange(parameter, base);
        }

        int64_t alignment = hood.of;
        int64_t floorVal = hood.of;
        if(alignVal.has_value() && *alignVal > 1)
        {
            const auto lcmVal = safeLcm(hood.of, *alignVal);
            if(!lcmVal.has_value())
            {
                return clampToRange(parameter, base);
            }
            alignment = *lcmVal;
            floorVal = alignment;
            if(hood.keepAboveAlign && anchorAlign.has_value() && base > *anchorAlign)
            {
                // Keep a strictly-above-alignment anchor (e.g. grouped C > groups) strictly above
                // the (possibly perturbed) alignTo value, so stepping down never collapses a
                // grouped shape into depthwise.
                if(*alignVal >= std::numeric_limits<int64_t>::max() - alignment)
                {
                    return clampToRange(parameter, base);
                }
                const auto minStrict = *alignVal + 1;
                floorVal = ((minStrict + alignment - 1) / alignment) * alignment;
            }
        }

        // At or above the alignment, align first so a misaligned anchor does not carry its
        // misalignment through every perturbation.
        const auto aligned
            = std::max(floorVal,
                       static_cast<int64_t>(
                           std::llround(static_cast<double>(base) / static_cast<double>(alignment)))
                           * alignment);
        const auto step = hood.steps.at(choose(hood.steps.size()));
        const auto candidate = std::max(floorVal, aligned + (step * alignment));
        if(!hood.alignTo.empty() && alignVal.has_value() && *alignVal > 1)
        {
            const auto effectiveStep = safeLcm(alignment, parameter.step);
            if(!effectiveStep.has_value())
            {
                return clampToRange(parameter, base);
            }
            const auto low = parameterFloor(parameter);
            const auto high = parameter.range.has_value() ? parameter.range->second
                                                          : std::numeric_limits<int64_t>::max();
            const auto effectiveLow = std::max(low, floorVal);
            if(effectiveLow <= high)
            {
                const auto snapped = snapToStep(
                    std::clamp(candidate, low, high), *effectiveStep, effectiveLow, high);
                if(snapped >= effectiveLow && snapped <= high && snapped % *effectiveStep == 0)
                {
                    return snapped;
                }
            }
            return clampToRange(parameter, base);
        }
        return clampToRange(parameter, candidate);
    }
    case Neighbourhood::Kind::VALUES:
        return clampToRange(parameter, hood.values.at(choose(hood.values.size())));
    case Neighbourhood::Kind::MIRROR:
    {
        const auto followed = integerAt(drawnSoFar, hood.mirrors);
        if(!followed.has_value())
        {
            return clampToRange(parameter, base);
        }
        const auto anchorFollowed = integerAt(anchor, hood.mirrors);
        const auto proportion
            = anchorFollowed.has_value() && *anchorFollowed != 0
                  ? static_cast<double>(base) / static_cast<double>(*anchorFollowed)
                  : 1.0;
        const auto ratio = hood.ratios.empty() ? 1.0 : hood.ratios.at(choose(hood.ratios.size()));
        return clampToRange(parameter,
                            static_cast<int64_t>(
                                std::llround(static_cast<double>(*followed) * proportion * ratio)));
    }
    default:
        return clampToRange(parameter, base);
    }
}

/// @brief Moves @p anchor within the declared neighbourhood, leaving categoricals alone.
///
/// Parameters with no declared neighbourhood keep the anchor's value, so e.g. padding does not
/// drift just because it is numeric; nor does one at a value its neighbourhood holds.
inline ProblemPoint perturbWithinNeighbourhood(const OperationMetadata& metadata,
                                               const ProblemPoint& anchor,
                                               std::mt19937_64& rng)
{
    ProblemPoint point;
    for(const auto index : metadata.perturbationOrder) // mirrored and align_to targets first
    {
        const auto& parameter = metadata.parameters.at(index);
        const auto found = anchor.find(parameter.name);
        if(found == anchor.end())
        {
            continue;
        }
        point[parameter.name] = found->second;

        if(parameter.type != ParameterType::INT64 && parameter.type != ParameterType::FLOAT64)
        {
            continue;
        }
        const auto hood = metadata.neighbourhood.find(parameter.name);
        const auto base = integerAt(anchor, parameter.name);
        if(hood == metadata.neighbourhood.end() || !base.has_value()
           || isHeldValue(hood->second, *base))
        {
            continue;
        }
        if(hood->second.kind == Neighbourhood::Kind::MIRROR
           && !mirrorsOnAnchor(hood->second, anchor, hood->second.mirrors))
        {
            point[parameter.name] = clampToRange(parameter, *base);
            continue;
        }
        bool alignToMirrorsThis = false;
        if(hood->second.kind == Neighbourhood::Kind::MULTIPLE && !hood->second.alignTo.empty())
        {
            const auto aligned = metadata.neighbourhood.find(hood->second.alignTo);
            alignToMirrorsThis = aligned != metadata.neighbourhood.end()
                                 && mirrorsOnAnchor(aligned->second, anchor, parameter.name);
        }
        point[parameter.name]
            = perturbOne(parameter, hood->second, *base, anchor, point, rng, alignToMirrorsThis);
    }
    return point;
}

} // namespace detail
} // namespace hipdnn_corpus_gen
