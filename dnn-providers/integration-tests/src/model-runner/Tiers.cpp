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
        pin.ticket = entry.at("ticket", pinWhere).asScalar(pinWhere + ".ticket");
        if(const YamlNode* engines = entry.find("engines"); engines != nullptr)
        {
            for(const YamlNode& e : engines->seq)
            {
                pin.engines.push_back(e.asScalar(pinWhere + ".engines"));
            }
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

std::uint64_t modelFingerprint(const std::string& modelBytes)
{
    return fnv1a64(std::to_string(GENERATOR_VERSION), fnv1a64(modelBytes));
}

std::string fingerprintBytes(const Model& model, const std::filesystem::path& dir)
{
    std::string bytes = detail::readFileBytes(dir / "model.yaml");
    if(!model.shapeGroupsFile.empty())
    {
        bytes += detail::readFileBytes(dir / model.shapeGroupsFile);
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

} // namespace hipdnn_integration_tests::model_runner
