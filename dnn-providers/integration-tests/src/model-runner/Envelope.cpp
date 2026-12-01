// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/Envelope.hpp"

#include <algorithm>
#include <stdexcept>

#include "model-runner/ModelLoader.hpp"
#include "model-runner/detail/Yaml.hpp"

namespace hipdnn_integration_tests::model_runner
{
namespace
{

using detail::YamlNode;

std::vector<std::string> readGpus(const YamlNode& node, const std::string& where)
{
    if(!node.isSeq() || node.seq.empty())
    {
        throw std::runtime_error(where + ": gpus must be a non-empty list");
    }
    std::vector<std::string> gpus;
    for(const YamlNode& item : node.seq)
    {
        const std::string& gpu = item.asScalar(where);
        if(std::find(gpus.begin(), gpus.end(), gpu) != gpus.end())
        {
            throw std::runtime_error(where + ": duplicate GPU '" + gpu + "'");
        }
        gpus.push_back(gpu);
    }
    return gpus;
}

bool listed(const std::vector<std::string>& gpus, const std::string& gpu)
{
    return std::find(gpus.begin(), gpus.end(), gpu) != gpus.end();
}

} // namespace

bool Envelope::covers(const std::string& gpu) const
{
    return listed(gpus, gpu);
}

std::vector<ForbidRule> Envelope::rulesFor(const std::string& gpu) const
{
    std::vector<ForbidRule> out;
    for(const EnvelopeRule& entry : rules)
    {
        if(entry.gpus.empty() || listed(entry.gpus, gpu))
        {
            out.push_back(entry.rule);
        }
    }
    return out;
}

std::filesystem::path envelopePath(const std::filesystem::path& modelDir, const std::string& engine)
{
    std::string name = engine;
    std::replace(name.begin(), name.end(), ':', '_');
    return modelDir / "envelopes" / (name + ".yaml");
}

std::optional<Envelope> loadEnvelope(const Model& model,
                                     const std::filesystem::path& modelDir,
                                     const std::string& engine)
{
    const std::filesystem::path file = envelopePath(modelDir, engine);
    if(!std::filesystem::exists(file))
    {
        return std::nullopt;
    }
    Envelope envelope = parseEnvelope(model, detail::readFileBytes(file), file.string());
    if(envelope.engine != engine)
    {
        throw std::runtime_error(file.string() + ": engine is '" + envelope.engine + "', not '"
                                 + engine + "'");
    }
    return envelope;
}

Envelope parseEnvelope(const Model& model, const std::string& text, const std::string& where)
{
    const YamlNode root = detail::parseYaml(text, where);
    Envelope envelope;
    envelope.engine = root.at("engine", where).asScalar(where + ": engine");
    if(const YamlNode* use = root.find("use"); use != nullptr)
    {
        const std::string& value = use->asScalar(where + ": use");
        if(value == "narrow_only")
        {
            envelope.use = EnvelopeUse::NarrowOnly;
        }
        else if(value != "narrow_and_claim")
        {
            throw std::runtime_error(where + ": use must be narrow_and_claim or narrow_only, not '"
                                     + value + "'");
        }
    }
    envelope.gpus = readGpus(root.at("gpus", where), where + ": gpus");
    const YamlNode& rules = root.at("rules", where);
    if(!rules.isSeq())
    {
        throw std::runtime_error(where + ": rules must be a list");
    }
    for(const YamlNode& entry : rules.seq)
    {
        std::vector<ForbidRule> read;
        readRule(model, entry, where + ": rules", RuleSource::Envelope, read);
        std::vector<std::string> gpus;
        if(const YamlNode* gpusNode = entry.find("gpus"); gpusNode != nullptr)
        {
            const std::string gpusWhere
                = where + ": rules (" + entry.at("id", where).scalar + ").gpus";
            gpus = readGpus(*gpusNode, gpusWhere);
            for(const std::string& gpu : gpus)
            {
                if(!envelope.covers(gpu))
                {
                    throw std::runtime_error(gpusWhere + ": GPU '" + gpu
                                             + "' is not in the envelope's gpus");
                }
            }
        }
        for(ForbidRule& rule : read)
        {
            envelope.rules.push_back({std::move(rule), gpus});
        }
    }
    return envelope;
}

std::optional<std::vector<ForbidRule>> envelopeRules(const std::optional<Envelope>& envelope,
                                                     const std::string& gpu)
{
    if(!envelope || !envelope->covers(gpu))
    {
        return std::nullopt;
    }
    return envelope->rulesFor(gpu);
}

std::optional<std::vector<ForbidRule>> claimRules(const std::optional<Envelope>& envelope,
                                                  const std::string& gpu)
{
    if(envelope && envelope->use == EnvelopeUse::NarrowOnly)
    {
        return std::nullopt;
    }
    return envelopeRules(envelope, gpu);
}

bool insideEnvelope(const std::vector<ForbidRule>& rules, const Case& c)
{
    return std::none_of(
        rules.begin(), rules.end(), [&](const ForbidRule& rule) { return ruleMatches(rule, c); });
}

Model narrowModel(const Model& model, const std::vector<ForbidRule>& rules, const Case& base)
{
    for(const ForbidRule& rule : rules)
    {
        if(ruleMatches(rule, base))
        {
            throw std::runtime_error("the base case breaks envelope rule " + rule.id);
        }
    }
    Model narrowed = model;
    narrowed.rules.insert(narrowed.rules.end(), rules.begin(), rules.end());
    finalizeModel(narrowed, false);
    return narrowed;
}

} // namespace hipdnn_integration_tests::model_runner
