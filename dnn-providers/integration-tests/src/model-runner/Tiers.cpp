// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/Tiers.hpp"

#include <algorithm>
#include <stdexcept>

#include "model-runner/CaseKey.hpp"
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
        pin.values = completeFromPlainBase(model, partial, pinWhere);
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

void keepPinsFor(std::vector<Pin>& pins, ShapesMode mode)
{
    if(mode == ShapesMode::All)
    {
        return;
    }
    const bool keepReal = mode == ShapesMode::Real;
    pins.erase(std::remove_if(pins.begin(),
                              pins.end(),
                              [&](const Pin& pin) { return pin.realModel != keepReal; }),
               pins.end());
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

RunSequence::RunSequence(const Model& model,
                         const std::vector<Pin>& pins,
                         std::string_view tier,
                         bool increment,
                         const Selection& selection,
                         std::optional<std::uint64_t> start)
    : _generated(start ? tierRange(model.tierCounts, tier, increment, *start)
                       : tierRange(model.tierCounts, tier, increment))
{
    const std::uint64_t generatedCount = _generated.end - _generated.begin;
    if(selection.count && selection.start + *selection.count > generatedCount)
    {
        _generated.end = _generated.begin + selection.start + *selection.count;
        return;
    }
    const std::size_t t = tierIndex(tier, "--tier");
    for(std::size_t p = 0; p < pins.size(); ++p)
    {
        if(increment ? pins[p].tier == t : pins[p].tier <= t)
        {
            _pins.push_back(p);
        }
    }
}

std::optional<std::uint64_t> RunSequence::generatedPosition(std::uint64_t j) const
{
    const std::uint64_t generatedCount = _generated.end - _generated.begin;
    if(j < generatedCount)
    {
        return _generated.begin + j;
    }
    return std::nullopt;
}

std::size_t RunSequence::pinIndex(std::uint64_t j) const
{
    return _pins.at(static_cast<std::size_t>(j - (_generated.end - _generated.begin)));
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
