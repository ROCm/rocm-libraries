// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/RunRecord.hpp"

#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace hipdnn_integration_tests::model_runner
{
namespace
{

void appendJsonString(std::string& out, const std::string& text)
{
    out += '"';
    for(const char c : text)
    {
        const auto u = static_cast<unsigned char>(c);
        if(c == '"' || c == '\\')
        {
            out += '\\';
            out += c;
        }
        else if(u < 0x20U)
        {
            char buffer[8];
            std::snprintf(buffer, sizeof(buffer), "\\u%04x", static_cast<unsigned>(u));
            out += buffer;
        }
        else
        {
            out += c;
        }
    }
    out += '"';
}

void appendField(std::string& out, const char* name, const std::string& value)
{
    if(out.size() > 1)
    {
        out += ',';
    }
    appendJsonString(out, name);
    out += ':';
    appendJsonString(out, value);
}

} // namespace

std::string toJsonLine(const CaseRecord& record)
{
    std::string out = "{";
    appendField(out, "op", record.op);
    appendField(out, "name", record.name);
    appendField(out, "key", record.key);
    appendField(out, "verdict", record.verdict);
    if(!record.cause.empty())
    {
        appendField(out, "cause", record.cause);
    }
    if(!record.ticket.empty())
    {
        appendField(out, "ticket", record.ticket);
    }
    appendField(out, "engine", record.engine);
    appendField(out, "gpu", record.gpu);
    out += ",\"i\":" + std::to_string(record.position);
    if(!record.pin.empty())
    {
        appendField(out, "pin", record.pin);
    }
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.3f", record.wallMs);
    out += ",\"wall_ms\":";
    out += buffer;
    if(record.validateRefused)
    {
        out += ",\"validate_refused\":true";
    }
    if(!record.declineStage.empty())
    {
        appendField(out, "decline_stage", record.declineStage);
    }
    if(!record.probe.empty())
    {
        appendField(out, "probe", record.probe);
    }
    if(!record.envelope.empty())
    {
        appendField(out, "envelope", record.envelope);
    }
    if(!record.gaps.empty())
    {
        appendField(out, "gaps", record.gaps);
    }
    if(!record.detail.empty())
    {
        appendField(out, "detail", record.detail);
    }
    if(!record.values.empty())
    {
        appendField(out, "values", record.values);
    }
    out += '}';
    return out;
}

std::string
    startedJsonLine(std::uint64_t position, const std::string& key, const std::string& values)
{
    std::string out = "{\"started\":true";
    out += ",\"i\":" + std::to_string(position);
    appendField(out, "key", key);
    if(!values.empty())
    {
        appendField(out, "values", values);
    }
    out += '}';
    return out;
}

std::string jsonObjectLine(const std::vector<std::pair<std::string, std::string>>& fields)
{
    std::string out = "{";
    for(const auto& [name, value] : fields)
    {
        appendField(out, name.c_str(), value);
    }
    out += '}';
    return out;
}

std::string mrLine(const CaseRecord& record)
{
    std::string out = "MR op=" + record.op + " name=" + record.name + " key=" + record.key
                      + " verdict=" + record.verdict + " engine=" + record.engine
                      + " gpu=" + record.gpu + " i=" + std::to_string(record.position);
    if(!record.pin.empty())
    {
        out += " pin=" + record.pin;
    }
    return out;
}

bool shouldProposePinEngine(const std::string& pin,
                            bool pinRequiresEngine,
                            const std::string& verdict,
                            const std::string& cause)
{
    return !pin.empty() && !pinRequiresEngine && verdict == "PASS"
           && (cause == "accepted" || cause == "unclaimed_support");
}

std::string pinEngineProposalJson(const std::string& op,
                                  const std::string& engine,
                                  const std::string& gpu,
                                  const std::set<std::string>& pins)
{
    std::string out = "{";
    appendField(out, "op", op);
    appendField(out, "engine", engine);
    appendField(out, "gpu", gpu);
    out += ",\"pins\":[";
    bool first = true;
    for(const std::string& pin : pins)
    {
        if(!first)
        {
            out += ',';
        }
        first = false;
        appendJsonString(out, pin);
    }
    out += "]}";
    return out;
}

std::string
    shardedFileName(const std::string& stem, const std::string& extension, const ShardSpec& shard)
{
    if(shard.total == 1)
    {
        return stem + extension;
    }
    return stem + "." + std::to_string(shard.index) + "of" + std::to_string(shard.total)
           + extension;
}

std::string recordsFileName(const ShardSpec& shard)
{
    return shardedFileName("records", ".jsonl", shard);
}

std::ofstream openRecords(const std::string& reportDir, const ShardSpec& shard, bool append)
{
    std::ofstream records;
    if(reportDir.empty())
    {
        return records;
    }
    std::filesystem::create_directories(reportDir);
    const std::filesystem::path file = std::filesystem::path(reportDir) / recordsFileName(shard);
    records.open(file, std::ios::binary | (append ? std::ios::app : std::ios::trunc));
    if(!records)
    {
        throw std::runtime_error("cannot write " + file.string());
    }
    return records;
}

void writeLedgerDeltaFiles(const std::filesystem::path& dir,
                           const ShardSpec& shard,
                           bool on,
                           const std::string& ledgerDeltaJson,
                           const std::string& proposalJson)
{
    if(!on)
    {
        return;
    }
    const std::filesystem::path deltaFile = dir / shardedFileName("ledger-delta", ".json", shard);
    std::ofstream delta(deltaFile, std::ios::binary | std::ios::trunc);
    delta << ledgerDeltaJson << "\n";
    if(!delta)
    {
        throw std::runtime_error("cannot write " + deltaFile.string());
    }
    const std::filesystem::path proposalFile
        = dir / shardedFileName("pin-engine-proposals", ".json", shard);
    std::ofstream proposals(proposalFile, std::ios::binary | std::ios::trunc);
    proposals << proposalJson << "\n";
    if(!proposals)
    {
        throw std::runtime_error("cannot write " + proposalFile.string());
    }
}

void RunSummary::add(const std::string& verdict,
                     const std::string& cause,
                     const std::string& envelope)
{
    ++_counts[verdict];
    ++_causes[cause];
    ++_total;
    _inside += envelope == "inside" ? 1 : 0;
    _outside += envelope == "outside" ? 1 : 0;
}

std::uint64_t RunSummary::count(const std::string& verdict) const
{
    const auto it = _counts.find(verdict);
    return it == _counts.end() ? 0 : it->second;
}

std::uint64_t RunSummary::causeCount(const std::string& cause) const
{
    const auto it = _causes.find(cause);
    return it == _causes.end() ? 0 : it->second;
}

void RunSummary::print(std::ostream& out) const
{
    for(const auto& [verdict, n] : _counts)
    {
        out << "MR-SUMMARY " << verdict << "=" << n << "\n";
    }
    for(const auto& [cause, n] : _causes)
    {
        out << "MR-CAUSE " << cause << "=" << n << "\n";
    }
    out << "MR-SUMMARY total=" << _total << "\n";
    out << "MR-SUMMARY envelope_inside=" << _inside << " envelope_outside=" << _outside << "\n";
    out << "MR-SUMMARY late_decline=" << causeCount("late_decline") << "\n";
    out << "MR-SUMMARY unclaimed_support="
        << causeCount("unclaimed_support") + causeCount("unclaimed_support_mismatch") << "\n";
}

} // namespace hipdnn_integration_tests::model_runner
