// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <map>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace hipdnn_integration_tests::model_runner
{

struct CaseRecord
{
    std::string op;
    std::string name;
    std::string key;
    std::string verdict;
    // The verdict-table cell, for example declined or mismatch.
    std::string cause;
    // The ticket of a matching [[defect_skips]] entry.
    std::string ticket;
    std::string engine;
    std::string gpu;
    std::uint64_t position = 0;
    std::string pin;
    double wallMs = 0.0;
    bool validateRefused = false;
    // axis=value pairs of the case, joined by commas.
    std::string values;
    // Why the case got its verdict: a decline reason, an error, or the first mismatch report.
    std::string detail;
    // ranking, plan_build or execute when the engine declined the case.
    std::string declineStage;
    // ranking or plan in a probe run.
    std::string probe;
    // inside or outside the engine's envelope for this GPU; empty when there is no envelope.
    std::string envelope;
};

// One JSON object on one line, without the trailing newline.
std::string toJsonLine(const CaseRecord& record);

// One JSON object of string fields on one line, without the trailing newline.
std::string jsonObjectLine(const std::vector<std::pair<std::string, std::string>>& fields);

// MR op=<op> name=<name> key=<key> verdict=<v> engine=<e> gpu=<arch> i=<position> [pin=<id>]
std::string mrLine(const CaseRecord& record);

class RunSummary
{
public:
    // `envelope` is inside, outside or empty.
    void
        add(const std::string& verdict, const std::string& cause, const std::string& envelope = "");

    std::uint64_t count(const std::string& verdict) const;

    std::uint64_t causeCount(const std::string& cause) const;

    // One "MR-SUMMARY <verdict>=<n>" line per verdict seen and one "MR-CAUSE <cause>=<n>" line per
    // cause seen, each in alphabetical order, then the total. Then the cases inside and outside
    // the envelope, the late declines, and the unclaimed_support cases with or without a
    // mismatch.
    void print(std::ostream& out) const;

private:
    std::map<std::string, std::uint64_t> _counts;
    std::map<std::string, std::uint64_t> _causes;
    std::uint64_t _total = 0;
    std::uint64_t _inside = 0;
    std::uint64_t _outside = 0;
};

} // namespace hipdnn_integration_tests::model_runner
