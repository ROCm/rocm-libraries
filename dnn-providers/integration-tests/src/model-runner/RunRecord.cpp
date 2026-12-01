// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/RunRecord.hpp"

#include <cstdio>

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
