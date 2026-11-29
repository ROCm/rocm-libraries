// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/Ledger.hpp"

#include <stdexcept>

#include <nlohmann/json.hpp>

#include "model-runner/detail/Yaml.hpp"

namespace hipdnn_integration_tests::model_runner
{

Ledger Ledger::load(const std::filesystem::path& file,
                    const std::string& engine,
                    const std::string& gpu)
{
    Ledger ledger;
    ledger._engine = engine;
    ledger._gpu = gpu;
    if(!std::filesystem::exists(file))
    {
        return ledger;
    }
    const std::string where = file.string();
    nlohmann::json root;
    try
    {
        root = nlohmann::json::parse(detail::readFileBytes(file));
    }
    catch(const nlohmann::json::exception& e)
    {
        throw std::runtime_error(where + ": not JSON: " + e.what());
    }
    if(!root.is_object() || !root.contains("engines") || !root["engines"].is_object())
    {
        throw std::runtime_error(where + ": needs an \"engines\" object");
    }
    const nlohmann::json& engines = root["engines"];
    if(!engines.contains(engine))
    {
        return ledger;
    }
    const nlohmann::json& gpus = engines[engine];
    if(!gpus.is_object())
    {
        throw std::runtime_error(where + ": engine " + engine + " needs an object of GPU lists");
    }
    if(!gpus.contains(gpu))
    {
        return ledger;
    }
    const nlohmann::json& keys = gpus[gpu];
    if(!keys.is_array())
    {
        throw std::runtime_error(where + ": " + engine + "/" + gpu + " needs an array of keys");
    }
    for(const nlohmann::json& key : keys)
    {
        if(!key.is_string())
        {
            throw std::runtime_error(where + ": " + engine + "/" + gpu + " holds a key that is "
                                     + "not a string");
        }
        ledger._keys.insert(key.get<std::string>());
    }
    return ledger;
}

bool Ledger::contains(const std::string& key) const
{
    return _keys.count(key) != 0;
}

void Ledger::noteAcceptedCorrect(const std::string& key)
{
    if(!contains(key))
    {
        _added.insert(key);
    }
}

void Ledger::noteDeclined(const std::string& key)
{
    if(contains(key))
    {
        _removed.insert(key);
    }
}

std::string Ledger::deltaJson(const std::string& op) const
{
    nlohmann::ordered_json delta;
    delta["op"] = op;
    delta["engine"] = _engine;
    delta["gpu"] = _gpu;
    delta["add"] = nlohmann::ordered_json::array();
    for(const std::string& key : _added)
    {
        delta["add"].push_back(key);
    }
    delta["remove"] = nlohmann::ordered_json::array();
    for(const std::string& key : _removed)
    {
        delta["remove"].push_back(key);
    }
    return delta.dump(2);
}

std::size_t Ledger::addedCount() const
{
    return _added.size();
}

std::size_t Ledger::removedCount() const
{
    return _removed.size();
}

} // namespace hipdnn_integration_tests::model_runner
