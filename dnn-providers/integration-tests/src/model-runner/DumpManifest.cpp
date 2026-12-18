// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/DumpManifest.hpp"

#include <algorithm>
#include <fstream>
#include <set>
#include <sstream>
#include <system_error>
#include <utility>
#include <vector>

namespace hipdnn_integration_tests::model_runner
{
namespace
{

namespace itb = hipdnn_integration_tests::bundle;

const char* roleName(itb::DumpRole role)
{
    switch(role)
    {
    case itb::DumpRole::In:
        return "in";
    case itb::DumpRole::Ref:
        return "ref";
    case itb::DumpRole::Eng:
        return "eng";
    default:
        return "";
    }
}

nlohmann::json valuesObject(const std::string& values)
{
    nlohmann::json out = nlohmann::json::object();
    std::stringstream stream(values);
    std::string item;
    while(std::getline(stream, item, ','))
    {
        const auto eq = item.find('=');
        out[item.substr(0, eq)] = eq == std::string::npos ? std::string() : item.substr(eq + 1);
    }
    return out;
}

nlohmann::json optionalText(const std::string& text)
{
    return text.empty() ? nlohmann::json(nullptr) : nlohmann::json(text);
}

nlohmann::json tensorEntry(const itb::DumpedTensor& tensor)
{
    return {{"label", tensor.id},
            {"role", roleName(tensor.role)},
            {"uid", tensor.uid},
            {"dtype", tensor.dtype},
            {"dims", tensor.dims},
            {"bytes", tensor.bytes}};
}

nlohmann::json listObject(const CaseRecord& record, const DumpListFacts& list)
{
    return {{"cases", list.cases},
            {"generator", optionalText(list.generator)},
            {"max_changes", list.maxChanges},
            {"tier", optionalText(list.tier)},
            {"list_seed", list.listSeed ? nlohmann::json(*list.listSeed) : nlohmann::json()},
            {"stream", nullptr},
            {"position", record.position}};
}

nlohmann::json freshCase(const CaseRecord& record, const DumpListFacts& list)
{
    return {{"format", 1},
            {"name", record.name},
            {"key", record.key},
            {"op", record.op},
            {"values", valuesObject(record.values)},
            {"list", listObject(record, list)},
            {"data_seed", list.dataSeed},
            {"gpu", record.gpu},
            {"node_model", list.nodeModel},
            {"node", list.node},
            {"runner", {{"sha256_16", nullptr}, {"git", nullptr}}},
            {"layout", "logical dense row-major"},
            {"tensors", nlohmann::json::array()},
            {"engines", nlohmann::json::array()},
            {"engines_incomplete", nlohmann::json::array()},
            {"fit_formula", true}};
}

std::set<std::string> stringSet(const nlohmann::json& object, const char* key)
{
    std::set<std::string> out;
    if(object.contains(key))
    {
        for(const auto& item : object.at(key))
        {
            out.insert(item.get<std::string>());
        }
    }
    return out;
}

std::optional<nlohmann::json> readJson(const std::filesystem::path& path)
{
    const auto state = itb::detail::fileState(path);
    if(state == itb::detail::FileState::Absent)
    {
        return std::nullopt;
    }
    if(state == itb::detail::FileState::Other)
    {
        throw itb::DumpError(path.string() + " is not a regular file");
    }
    try
    {
        std::ifstream in(path);
        return nlohmann::json::parse(in);
    }
    catch(const nlohmann::json::exception& e)
    {
        throw itb::DumpError("cannot read " + path.string() + ": " + e.what());
    }
}

// True when `caseJson` lists the engine as complete and the engine's result and every output
// that the table names for it are regular files on disk.
bool listedAndIntact(const nlohmann::json& caseJson,
                     const std::filesystem::path& caseRoot,
                     const std::string& engineDir)
{
    if(stringSet(caseJson, "engines").count(engineDir) == 0
       || itb::detail::fileState(caseRoot / "eng" / engineDir / "result.json")
              != itb::detail::FileState::Regular)
    {
        return false;
    }
    for(const auto& row : caseJson.at("tensors"))
    {
        if(row.at("role").get<std::string>() == "eng"
           && itb::detail::fileState(caseRoot
                                     / itb::dumpRelativePath(itb::DumpRole::Eng,
                                                             row.at("label").get<std::string>(),
                                                             engineDir))
                  != itb::detail::FileState::Regular)
        {
            return false;
        }
    }
    return true;
}

// `base` with this run's list added to `list_also` when it differs from the case's own list.
nlohmann::json
    withListProvenance(nlohmann::json base, const CaseRecord& record, const DumpListFacts& list)
{
    const nlohmann::json thisList = listObject(record, list);
    if(base.at("list") == thisList)
    {
        return base;
    }
    nlohmann::json& also = base["list_also"];
    if(!also.is_array())
    {
        also = nlohmann::json::array();
    }
    if(std::find(also.begin(), also.end(), thisList) == also.end())
    {
        also.push_back(thisList);
    }
    return base;
}

} // namespace

bool engineIsPublished(const std::filesystem::path& caseRoot, const std::string& engineDir)
{
    bool published = false;
    itb::dumpGuard("case.json", [&] {
        const auto existing = readJson(caseRoot / "case.json");
        published = existing.has_value() && listedAndIntact(*existing, caseRoot, engineDir);
    });
    return published;
}

bool prepareEnginePublication(const std::filesystem::path& caseRoot, const std::string& engineDir)
{
    bool intact = false;
    itb::dumpGuard("case folder", [&] {
        const auto existing = readJson(caseRoot / "case.json");
        intact = existing.has_value() && listedAndIntact(*existing, caseRoot, engineDir);
        if(intact)
        {
            return;
        }
        std::error_code error;
        std::filesystem::remove_all(caseRoot / "eng" / engineDir, error);
        if(error)
        {
            throw itb::DumpError("cannot remove " + (caseRoot / "eng" / engineDir).string() + ": "
                                 + error.message());
        }
        if(existing.has_value())
        {
            std::set<std::string> engines = stringSet(*existing, "engines");
            std::set<std::string> incomplete = stringSet(*existing, "engines_incomplete");
            if(engines.erase(engineDir) + incomplete.erase(engineDir) != 0)
            {
                nlohmann::json unlisted = *existing;
                unlisted["engines"] = engines;
                unlisted["engines_incomplete"] = incomplete;
                itb::writeFileAtomic(caseRoot / "case.json", unlisted.dump(1) + "\n");
            }
        }
    });
    return intact;
}

nlohmann::json mergedCaseJson(const std::optional<nlohmann::json>& existing,
                              const itb::OutputDumpSink& sink,
                              bool engineComplete,
                              const CaseRecord& record,
                              const DumpListFacts& list)
{
    nlohmann::json out = existing.has_value() ? withListProvenance(*existing, record, list)
                                              : freshCase(record, list);

    std::set<std::pair<std::string, std::string>> known;
    for(const auto& entry : out.at("tensors"))
    {
        known.emplace(entry.at("role").get<std::string>(), entry.at("label").get<std::string>());
    }
    bool hasLengths = false;
    for(const auto& tensor : sink.tensors)
    {
        hasLengths = hasLengths || tensor.id == "SeqLenQ" || tensor.id == "SeqLenKv";
        if(!engineComplete && tensor.role != itb::DumpRole::In)
        {
            continue;
        }
        if(known.emplace(roleName(tensor.role), tensor.id).second)
        {
            out["tensors"].push_back(tensorEntry(tensor));
        }
    }

    std::set<std::string> engines = stringSet(out, "engines");
    std::set<std::string> incomplete = stringSet(out, "engines_incomplete");
    if(engineComplete)
    {
        engines.insert(sink.engineDir);
        incomplete.erase(sink.engineDir);
    }
    else if(engines.count(sink.engineDir) == 0)
    {
        incomplete.insert(sink.engineDir);
    }
    out["engines"] = engines;
    out["engines_incomplete"] = incomplete;
    if(hasLengths || sink.raggedSkipped)
    {
        out["fit_formula"] = false;
    }
    return out;
}

nlohmann::json resultJson(const itb::OutputDumpSink& sink,
                          const CaseOutcome& outcome,
                          const CaseRecord& record,
                          const DumpListFacts& list)
{
    nlohmann::json tolerance = nlohmann::json::object();
    for(const auto& entry : sink.tolerances)
    {
        tolerance[entry.id] = {{"atol", entry.atol}, {"rtol", entry.rtol}, {"kind", entry.kind}};
    }
    return {
        {"verdict", record.verdict},
        {"cause", record.cause},
        {"engineRan", outcome.engineRan},
        {"harness_error",
         outcome.harnessError ? nlohmann::json(outcome.harnessMessage) : nlohmann::json(nullptr)},
        {"wall_ms", record.wallMs},
        {"tolerance", tolerance},
        {"declineStage", optionalText(record.declineStage)},
        {"engine", record.engine},
        {"oracle", list.oracle},
        {"job", nullptr},
        {"chunk", nullptr},
        {"position", record.position}};
}

void writeDumpManifests(const CaseOutcome& outcome,
                        const CaseRecord& record,
                        const DumpListFacts& list)
{
    const itb::OutputDumpSink& sink = outcome.dump;
    if(sink.root.empty() || (sink.tensors.empty() && !sink.published))
    {
        return;
    }
    itb::dumpGuard("manifests", [&] {
        const std::filesystem::path caseFile = sink.root / "case.json";
        if(sink.published)
        {
            const auto existing = readJson(caseFile);
            if(existing.has_value())
            {
                const nlohmann::json updated = withListProvenance(*existing, record, list);
                if(updated != *existing)
                {
                    itb::writeFileAtomic(caseFile, updated.dump(1) + "\n");
                }
            }
            return;
        }
        itb::writeFileAtomic(sink.root / "eng" / sink.engineDir / "result.json",
                             resultJson(sink, outcome, record, list).dump(1) + "\n");
        itb::writeFileAtomic(
            caseFile,
            mergedCaseJson(readJson(caseFile), sink, sink.outputsCaptured, record, list).dump(1)
                + "\n");
    });
}

} // namespace hipdnn_integration_tests::model_runner
