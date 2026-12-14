// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/Fuzz.hpp"

#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <system_error>

#include "model-runner/SplitMix64.hpp"
#include "model-runner/detail/Yaml.hpp"

namespace hipdnn_integration_tests::model_runner
{
namespace
{

std::uint64_t parseNumber(const std::string& text, const std::string& what)
{
    std::size_t used = 0;
    unsigned long long value = 0;
    try
    {
        value = std::stoull(text, &used);
    }
    catch(const std::exception&)
    {
        used = 0;
    }
    if(text.empty() || used != text.size() || text[0] == '-' || text[0] == '+')
    {
        throw std::invalid_argument(what + " is not a non-negative integer: '" + text + "'");
    }
    return value;
}

std::string optionalText(const std::optional<std::uint64_t>& value)
{
    return value.has_value() ? std::to_string(*value) : "none";
}

// Writes <file>.tmp and renames it over `file`.
void replaceFile(const std::filesystem::path& file, const std::string& content)
{
    std::filesystem::path temporary = file;
    temporary += ".tmp";
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        out << content;
        out.close();
        if(!out)
        {
            throw std::runtime_error("cannot write " + temporary.string());
        }
    }
    std::error_code error;
    std::filesystem::rename(temporary, file, error);
    if(error)
    {
        throw std::runtime_error("cannot rename " + temporary.string() + " to " + file.string()
                                 + ": " + error.message());
    }
}

const char* const STATE_FIELDS[] = {"op",
                                    "seed",
                                    "fingerprint",
                                    "data_mode",
                                    "split",
                                    "engine",
                                    "data_seed",
                                    "oracle",
                                    "nan_inf_one_element",
                                    "start",
                                    "end",
                                    "last_finished"};

} // namespace

FuzzSampler::FuzzSampler(const Model& model)
    : _sampler(model, {1, 1, 1})
{
}

void FuzzSampler::caseAt(std::uint64_t seed, std::uint64_t i, Case& out) const
{
    SplitMix64 rng(splitMix64(seed + splitMix64(i)));
    _sampler.sample(rng, out);
}

bool FuzzSampler::caseAtWithin(std::uint64_t seed,
                               std::uint64_t i,
                               std::uint64_t limit,
                               std::uint64_t maxDraws,
                               Case& out) const
{
    SplitMix64 rng(splitMix64(seed + splitMix64(i)));
    return _sampler.sampleWithin(rng, out, limit, maxDraws);
}

std::optional<DataMode> parseDataMode(std::string_view text)
{
    if(text == "normal")
    {
        return DataMode::Normal;
    }
    if(text == "nan-inf")
    {
        return DataMode::NanInf;
    }
    return std::nullopt;
}

const char* dataModeName(DataMode mode)
{
    return mode == DataMode::NanInf ? "nan-inf" : "normal";
}

ShardSpec parseSplit(const std::string& text)
{
    const std::size_t slash = text.find('/');
    if(slash == std::string::npos)
    {
        throw std::invalid_argument("split must be k/n, not '" + text + "'");
    }
    const ShardSpec split{parseNumber(text.substr(slash + 1), "split n"),
                          parseNumber(text.substr(0, slash), "split k")};
    if(split.total == 0 || split.index >= split.total)
    {
        throw std::invalid_argument("split k/n needs k < n, not '" + text + "'");
    }
    return split;
}

std::string splitText(const ShardSpec& split)
{
    return std::to_string(split.index) + "/" + std::to_string(split.total);
}

std::string formatFuzzState(const FuzzState& state)
{
    std::ostringstream out;
    out << "op=" << state.op << "\n"
        << "seed=" << state.seed << "\n"
        << "fingerprint=" << state.fingerprint << "\n"
        << "data_mode=" << dataModeName(state.dataMode) << "\n"
        << "split=" << splitText(state.split) << "\n"
        << "engine=" << state.engine << "\n"
        << "data_seed=" << state.dataSeed << "\n"
        << "oracle=" << state.oracle << "\n"
        << "nan_inf_one_element=" << (state.nanInfOneElement ? "1" : "0") << "\n"
        << "start=" << state.start << "\n"
        << "end=" << optionalText(state.end) << "\n"
        << "last_finished=" << optionalText(state.lastFinished) << "\n";
    return out.str();
}

FuzzState parseFuzzState(const std::string& text, const std::string& where)
{
    std::map<std::string, std::string> fields;
    std::istringstream in(text);
    std::string line;
    while(std::getline(in, line))
    {
        if(!line.empty() && line.back() == '\r')
        {
            line.pop_back();
        }
        if(line.empty())
        {
            continue;
        }
        const std::size_t eq = line.find('=');
        if(eq == std::string::npos)
        {
            throw std::runtime_error(where + ": line without '=': '" + line + "'");
        }
        const std::string name = line.substr(0, eq);
        bool known = false;
        for(const char* field : STATE_FIELDS)
        {
            known = known || name == field;
        }
        if(!known)
        {
            throw std::runtime_error(where + ": unknown field '" + name + "'");
        }
        if(!fields.emplace(name, line.substr(eq + 1)).second)
        {
            throw std::runtime_error(where + ": field '" + name + "' appears twice");
        }
    }
    for(const char* field : STATE_FIELDS)
    {
        if(fields.count(field) == 0)
        {
            throw std::runtime_error(where + ": missing field '" + field + "'");
        }
    }
    try
    {
        FuzzState state;
        state.op = fields["op"];
        state.seed = parseNumber(fields["seed"], "seed");
        state.fingerprint = fields["fingerprint"];
        const auto mode = parseDataMode(fields["data_mode"]);
        if(!mode)
        {
            throw std::invalid_argument("data_mode is not normal or nan-inf");
        }
        state.dataMode = *mode;
        state.split = parseSplit(fields["split"]);
        state.engine = fields["engine"];
        state.dataSeed = parseNumber(fields["data_seed"], "data_seed");
        state.oracle = fields["oracle"];
        const std::string& oneElement = fields["nan_inf_one_element"];
        if(oneElement != "0" && oneElement != "1")
        {
            throw std::invalid_argument("nan_inf_one_element is not 0 or 1");
        }
        state.nanInfOneElement = oneElement == "1";
        state.start = parseNumber(fields["start"], "start");
        if(fields["end"] != "none")
        {
            state.end = parseNumber(fields["end"], "end");
        }
        if(fields["last_finished"] != "none")
        {
            state.lastFinished = parseNumber(fields["last_finished"], "last_finished");
        }
        return state;
    }
    catch(const std::invalid_argument& e)
    {
        throw std::runtime_error(where + ": " + e.what());
    }
}

FuzzState loadFuzzState(const std::filesystem::path& file)
{
    if(!std::filesystem::exists(file))
    {
        throw std::runtime_error("no fuzz state file " + file.string());
    }
    return parseFuzzState(detail::readFileBytes(file), file.string());
}

void saveFuzzState(const FuzzState& state, const std::filesystem::path& file)
{
    replaceFile(file, formatFuzzState(state));
}

std::size_t trimFuzzRecords(const std::filesystem::path& file,
                            const std::optional<std::uint64_t>& lastFinished)
{
    if(!std::filesystem::exists(file))
    {
        return 0;
    }
    const std::string text = detail::readFileBytes(file);
    std::string kept;
    std::size_t dropped = 0;
    std::size_t begin = 0;
    while(begin < text.size())
    {
        const std::size_t end = text.find('\n', begin);
        if(end == std::string::npos)
        {
            ++dropped;
            break;
        }
        const std::string line = text.substr(begin, end - begin + 1);
        begin = end + 1;
        const std::size_t at = line.find(",\"i\":");
        bool keep = line.find("\"fuzz_header\"") != std::string::npos;
        if(!keep && at != std::string::npos && lastFinished.has_value())
        {
            keep = std::strtoull(line.c_str() + at + 5, nullptr, 10) <= *lastFinished;
        }
        if(keep)
        {
            kept += line;
        }
        else
        {
            ++dropped;
        }
    }
    if(dropped != 0)
    {
        replaceFile(file, kept);
    }
    return dropped;
}

std::string fuzzStateConflict(const FuzzState& saved, const FuzzState& run)
{
    auto differs = [](const char* name, const std::string& was, const std::string& is) {
        return std::string(name) + " was '" + was + "', this run has '" + is + "'";
    };
    if(saved.op != run.op)
    {
        return differs("op", saved.op, run.op);
    }
    if(saved.fingerprint != run.fingerprint)
    {
        return differs("model fingerprint", saved.fingerprint, run.fingerprint);
    }
    if(saved.seed != run.seed)
    {
        return differs("seed", std::to_string(saved.seed), std::to_string(run.seed));
    }
    if(saved.dataMode != run.dataMode)
    {
        return differs("data mode", dataModeName(saved.dataMode), dataModeName(run.dataMode));
    }
    if(saved.split.total != run.split.total || saved.split.index != run.split.index)
    {
        return differs("split", splitText(saved.split), splitText(run.split));
    }
    if(saved.engine != run.engine)
    {
        return differs("engine", saved.engine, run.engine);
    }
    if(saved.dataSeed != run.dataSeed)
    {
        return differs("data seed", std::to_string(saved.dataSeed), std::to_string(run.dataSeed));
    }
    if(saved.oracle != run.oracle)
    {
        return differs("oracle", saved.oracle, run.oracle);
    }
    if(saved.nanInfOneElement != run.nanInfOneElement)
    {
        return differs("nan_inf_one_element",
                       saved.nanInfOneElement ? "1" : "0",
                       run.nanInfOneElement ? "1" : "0");
    }
    return "";
}

std::filesystem::path defaultFuzzStatePath(const std::string& op,
                                           const std::string& engine,
                                           DataMode dataMode,
                                           std::uint64_t seed,
                                           const ShardSpec& split)
{
    std::string name = "mr-fuzz-" + op + "-" + engine + "-" + dataModeName(dataMode) + "-s"
                       + std::to_string(seed) + "-" + std::to_string(split.index) + "of"
                       + std::to_string(split.total) + ".state";
    for(char& ch : name)
    {
        const bool keep = (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z')
                          || (ch >= '0' && ch <= '9') || ch == '_' || ch == '.' || ch == '-';
        if(!keep)
        {
            ch = '_';
        }
    }
    return name;
}

} // namespace hipdnn_integration_tests::model_runner
