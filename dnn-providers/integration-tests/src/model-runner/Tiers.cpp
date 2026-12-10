// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/Tiers.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "model-runner/CaseKey.hpp"
#include "model-runner/OpHooks.hpp"
#include "model-runner/detail/Yaml.hpp"

namespace hipdnn_integration_tests::model_runner
{
namespace
{

using detail::YamlNode;

std::size_t tierIndex(std::string_view tier, const std::string& where)
{
    for(std::size_t t = 0; t < TIER_NAMES.size(); ++t)
    {
        if(TIER_NAMES[t] == tier)
        {
            return t;
        }
    }
    throw std::runtime_error(where + ": unknown tier '" + std::string(tier) + "'");
}

void appendFingerprintedFile(std::string& bytes,
                             const std::filesystem::path& dir,
                             const std::string& name)
{
    bytes += "#file " + name + "\n";
    for(const char c : detail::readFileBytes(dir / name))
    {
        if(c != '\r')
        {
            bytes += c;
        }
    }
}

std::string trim(const std::string& text)
{
    const std::size_t begin = text.find_first_not_of(" \t\r\n");
    if(begin == std::string::npos)
    {
        return "";
    }
    const std::size_t end = text.find_last_not_of(" \t\r\n");
    return text.substr(begin, end - begin + 1);
}

std::vector<std::string> asStringList(const YamlNode& node, const std::string& where)
{
    if(!node.isSeq())
    {
        throw std::runtime_error(where + ": must be a list");
    }
    std::vector<std::string> values;
    for(const YamlNode& v : node.seq)
    {
        values.push_back(v.asScalar(where));
    }
    return values;
}

std::vector<PinEngine> parsePinEngines(const YamlNode& engines, const std::string& where)
{
    std::vector<PinEngine> result;
    if(engines.isSeq())
    {
        for(const YamlNode& e : engines.seq)
        {
            result.push_back({e.asScalar(where), {}, {}});
        }
        return result;
    }
    if(!engines.isMap())
    {
        throw std::runtime_error(where + ": must be a list or a map");
    }
    for(const auto& [name, value] : engines.map)
    {
        const std::string engineWhere = where + "." + name;
        PinEngine pe;
        pe.engine = name;
        if(value.isSeq())
        {
            pe.gpus = asStringList(value, engineWhere + ".gpus");
        }
        else if(value.isMap())
        {
            for(const auto& [key, sub] : value.map)
            {
                if(key == "gpus")
                {
                    pe.gpus = asStringList(sub, engineWhere + ".gpus");
                }
                else if(key == "platforms")
                {
                    pe.platforms = asStringList(sub, engineWhere + ".platforms");
                }
                else
                {
                    throw std::runtime_error(engineWhere + ": unknown key '" + key + "'");
                }
            }
        }
        else
        {
            throw std::runtime_error(engineWhere
                                     + ": must be a list of GPUs or a map with gpus/platforms");
        }
        result.push_back(std::move(pe));
    }
    return result;
}

// Sets, in `partial`, the axis whose value is the fill profile `name`.
void setNamedFill(const Model& model,
                  const std::string& name,
                  Case& partial,
                  const std::string& where)
{
    int found = -1;
    std::size_t foundValue = 0;
    for(const FillProfileSet& set : model.fillProfiles)
    {
        const Axis& axis = model.axes[static_cast<std::size_t>(set.axis)];
        for(std::size_t v = 0; v < axis.values.size(); ++v)
        {
            if(axis.values[v].id != name || !set.byValue[v].has_value())
            {
                continue;
            }
            if(found >= 0)
            {
                throw std::runtime_error(where + ": '" + name + "' is a profile of axes "
                                         + model.axes[static_cast<std::size_t>(found)].id + " and "
                                         + axis.id + "; set the axis under values:");
            }
            found = set.axis;
            foundValue = v;
        }
    }
    if(found < 0)
    {
        throw std::runtime_error(where + ": unknown fill profile '" + name + "'");
    }
    if(partial[static_cast<std::size_t>(found)] != INACTIVE)
    {
        throw std::runtime_error(where + ": axis " + model.axes[static_cast<std::size_t>(found)].id
                                 + " is set twice");
    }
    partial[static_cast<std::size_t>(found)] = static_cast<int>(foundValue);
}

// The recipes of a pin's own `fill:` map, in canonical form, checked against the pin's case.
FillRecipes readInlineFill(const Model& model,
                           const YamlNode& node,
                           const Case& c,
                           const std::string& where)
{
    FillRecipes recipes;
    for(const auto& [tensorId, recipe] : node.map)
    {
        const std::string tensorWhere = where + ".fill." + tensorId;
        const TensorDef* tensor = findTensor(model, tensorId);
        if(tensor == nullptr)
        {
            throw std::runtime_error(tensorWhere + ": no tensor with this id");
        }
        if(!conditionHolds(tensor->when, c))
        {
            throw std::runtime_error(tensorWhere + ": tensor " + tensorId + " is not in this case");
        }
        for(const FillProfileSet& set : model.fillProfiles)
        {
            const int value = c[static_cast<std::size_t>(set.axis)];
            if(value != INACTIVE && set.byValue[static_cast<std::size_t>(value)].has_value()
               && set.byValue[static_cast<std::size_t>(value)]->count(tensorId) != 0)
            {
                const Axis& axis = model.axes[static_cast<std::size_t>(set.axis)];
                throw std::runtime_error(tensorWhere + ": tensor " + tensorId
                                         + " is already filled by " + axis.id + "="
                                         + axis.values[static_cast<std::size_t>(value)].id);
            }
        }
        recipes.emplace(tensorId, canonicalFillRecipe(recipe.asScalar(tensorWhere), tensorWhere));
    }
    return recipes;
}

} // namespace

std::vector<Pin> parsePins(const Model& model, const std::string& text, const std::string& where)
{
    const YamlNode root = detail::parseYaml(text, where);
    const YamlNode& list = root.at("pins", where);
    if(!list.isSeq())
    {
        throw std::runtime_error(where + ": pins must be a list");
    }
    std::vector<Pin> pins;
    for(const YamlNode& entry : list.seq)
    {
        Pin pin;
        pin.id = entry.at("id", where).asScalar(where + ": pins.id");
        const std::string pinWhere = where + ": pin " + pin.id;
        for(const Pin& seen : pins)
        {
            if(seen.id == pin.id)
            {
                throw std::runtime_error(pinWhere + ": duplicate pin id");
            }
        }
        pin.tier = tierIndex(entry.at("tier", pinWhere).asScalar(pinWhere + ".tier"), pinWhere);
        pin.reason = entry.at("reason", pinWhere).asScalar(pinWhere + ".reason");
        if(const YamlNode* flag = entry.find("real_model"); flag != nullptr)
        {
            const std::string& value = flag->asScalar(pinWhere + ".real_model");
            if(value != "true" && value != "false")
            {
                throw std::runtime_error(pinWhere + ": real_model must be true or false, got '"
                                         + value + "'");
            }
            pin.realModel = value == "true";
        }
        if(const YamlNode* engines = entry.find("engines"); engines != nullptr)
        {
            pin.engines = parsePinEngines(*engines, pinWhere + ".engines");
        }
        Case partial(model.axes.size(), INACTIVE);
        if(const YamlNode* values = entry.find("values"); values != nullptr)
        {
            for(const auto& [axisId, value] : values->map)
            {
                const int a = model.axisIndex(axisId);
                if(a < 0)
                {
                    throw std::runtime_error(pinWhere + ": unknown axis '" + axisId + "'");
                }
                const Axis& axis = model.axes[static_cast<std::size_t>(a)];
                const std::string& id = value.asScalar(pinWhere);
                int index = -1;
                for(std::size_t v = 0; v < axis.values.size(); ++v)
                {
                    if(axis.values[v].id == id)
                    {
                        index = static_cast<int>(v);
                    }
                }
                if(index < 0)
                {
                    throw std::runtime_error(pinWhere + ": axis " + axisId + " has no value '" + id
                                             + "'");
                }
                partial[static_cast<std::size_t>(a)] = index;
            }
        }
        const YamlNode* fill = entry.find("fill");
        if(fill != nullptr && fill->isScalar())
        {
            setNamedFill(model, fill->scalar, partial, pinWhere);
        }
        else if(fill != nullptr && !(fill->isMap() && !fill->map.empty()))
        {
            throw std::runtime_error(pinWhere
                                     + ": fill must be a profile name or a map of recipes");
        }
        pin.values = completeFromPlainBase(model, partial, pinWhere);
        if(fill != nullptr && fill->isMap())
        {
            pin.fill = readInlineFill(model, *fill, pin.values, pinWhere);
        }
        pins.push_back(std::move(pin));
    }
    return pins;
}

std::vector<Pin> loadPins(const Model& model, const std::filesystem::path& dir)
{
    const std::filesystem::path file = dir / "pins.yaml";
    if(!std::filesystem::exists(file))
    {
        return {};
    }
    return parsePins(model, detail::readFileBytes(file), file.string());
}

std::vector<std::size_t>
    pinsOfTier(const std::vector<Pin>& pins, std::string_view tier, bool increment)
{
    const std::size_t t = tierIndex(tier, "--tier");
    std::vector<std::size_t> chosen;
    for(std::size_t p = 0; p < pins.size(); ++p)
    {
        if(increment ? pins[p].tier == t : pins[p].tier <= t)
        {
            chosen.push_back(p);
        }
    }
    return chosen;
}

std::uint64_t modelFingerprint(const std::string& modelBytes)
{
    return fnv1a64(std::to_string(GENERATOR_VERSION), fnv1a64(modelBytes));
}

std::string fingerprintBytes(const Model& model, const std::filesystem::path& dir)
{
    std::string bytes;
    appendFingerprintedFile(bytes, dir, "model.yaml");
    if(!model.shapeGroupsFile.empty())
    {
        appendFingerprintedFile(bytes, dir, model.shapeGroupsFile);
    }
    for(const char* optional : {"model.graph-template.json", "pins.yaml"})
    {
        if(std::filesystem::exists(dir / optional))
        {
            appendFingerprintedFile(bytes, dir, optional);
        }
    }
    return bytes;
}

void checkFingerprint(const Model& model, const std::filesystem::path& dir)
{
    if(model.generatorVersion != GENERATOR_VERSION)
    {
        throw std::runtime_error("model " + model.operation + " has generator_version "
                                 + std::to_string(model.generatorVersion)
                                 + "; this runner has generator version "
                                 + std::to_string(GENERATOR_VERSION));
    }
    const std::string expected = toHex16(modelFingerprint(fingerprintBytes(model, dir)));
    const std::string recorded = trim(detail::readFileBytes(dir / "fingerprint.txt"));
    if(recorded != expected)
    {
        throw std::runtime_error(
            "fingerprint mismatch for " + (dir / "model.yaml").string()
            + ": fingerprint.txt holds '" + recorded + "', the model gives '" + expected
            + "'. Review the change, then write the new value to fingerprint.txt");
    }
}

namespace
{

// The last position of `ranges` that a run of that one position can reach when the run starts at
// absolute position `begin`: the absolute end begin + position + 1 must not pass 2^64 - 1, since
// a larger end wraps and the run then stops at the end of the tier.
std::optional<std::uint64_t> lastReachable(const std::vector<PositionRange>& ranges,
                                           std::uint64_t begin)
{
    constexpr std::uint64_t MAX = std::numeric_limits<std::uint64_t>::max();
    if(begin >= MAX)
    {
        return std::nullopt;
    }
    const std::uint64_t limit = MAX - begin - 1;
    for(auto range = ranges.rbegin(); range != ranges.rend(); ++range)
    {
        if(range->begin <= limit)
        {
            return std::min(range->end - 1, limit);
        }
    }
    return std::nullopt;
}

} // namespace

RunSequence::RunSequence(const Model& model,
                         std::string_view tier,
                         bool increment,
                         const Selection& selection,
                         std::optional<std::uint64_t> start)
    : _generated(start ? tierRange(model.tierCounts, tier, increment, *start)
                       : tierRange(model.tierCounts, tier, increment))
{
    const std::uint64_t generatedCount = _generated.end - _generated.begin;
    if(!selection.ranges.empty())
    {
        const std::optional<std::uint64_t> last = lastReachable(selection.ranges, _generated.begin);
        if(last && *last + 1 > generatedCount)
        {
            _generated.end = _generated.begin + *last + 1;
        }
    }
    else if(selection.count && selection.start + *selection.count > generatedCount)
    {
        _generated.end = _generated.begin + selection.start + *selection.count;
    }
}

bool pinNamesEngine(const Pin& pin,
                    const std::string& engine,
                    const std::string& gpu,
                    const std::string& platform)
{
    for(const PinEngine& candidate : pin.engines)
    {
        if(candidate.engine != engine)
        {
            continue;
        }
        const bool gpuMatches = candidate.gpus.empty()
                                || std::find(candidate.gpus.begin(), candidate.gpus.end(), gpu)
                                       != candidate.gpus.end();
        const bool platformMatches
            = candidate.platforms.empty()
              || std::find(candidate.platforms.begin(), candidate.platforms.end(), platform)
                     != candidate.platforms.end();
        if(gpuMatches && platformMatches)
        {
            return true;
        }
    }
    return false;
}

} // namespace hipdnn_integration_tests::model_runner
