// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <map>
#include <ostream>
#include <string>

namespace hipdnn_integration_tests::model_runner
{

struct CaseRecord
{
    std::string op;
    std::string name;
    std::string key;
    std::string verdict;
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
};

// One JSON object on one line, without the trailing newline.
std::string toJsonLine(const CaseRecord& record);

// MR op=<op> name=<name> key=<key> verdict=<v> engine=<e> gpu=<arch> i=<position> [pin=<id>]
std::string mrLine(const CaseRecord& record);

class RunSummary
{
public:
    void add(const std::string& verdict);

    std::uint64_t count(const std::string& verdict) const;

    // One "MR-SUMMARY <verdict>=<n>" line per verdict seen, in alphabetical order of verdict, then the total.
    void print(std::ostream& out) const;

private:
    std::map<std::string, std::uint64_t> _counts;
    std::uint64_t _total = 0;
};

} // namespace hipdnn_integration_tests::model_runner
