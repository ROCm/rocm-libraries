// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

#include <nlohmann/json.hpp>

#include "harness/bundle/OutputDump.hpp"
#include "model-runner/CaseExecutor.hpp"
#include "model-runner/RunRecord.hpp"

namespace hipdnn_integration_tests::model_runner
{

// The list a case came from, and the machine, as case.json records them.
struct DumpListFacts
{
    // generated, pins, model-reference-gaps or fuzz.
    std::string cases;
    std::string generator;
    int maxChanges = 0;
    std::string tier;
    // The seed the list was made with; empty when the run has none.
    std::optional<std::uint64_t> listSeed;
    std::uint64_t dataSeed = 0;
    std::string oracle;
    std::string node;
    std::string nodeModel;
};

// True when the case.json of `caseRoot` lists `engineDir` as a complete engine run and its result
// and every output of it that the table names are on disk. Throws bundle::DumpError.
bool engineIsPublished(const std::filesystem::path& caseRoot, const std::string& engineDir);

// Returns engineIsPublished(). When it is false, removes `eng/<engineDir>` and takes the engine
// out of the `engines` of case.json, so that a run which stops early leaves nothing advertised.
// Other engines, `in/` and `ref/` are not touched. Throws bundle::DumpError.
bool prepareEnginePublication(const std::filesystem::path& caseRoot, const std::string& engineDir);

// The case.json after one engine run of the case: `existing` (the file that an earlier run left,
// or nothing) with the run's tensors, engine and list added. The engine is listed in `engines`
// only when `engineComplete`; otherwise it is listed in `engines_incomplete`.
nlohmann::json mergedCaseJson(const std::optional<nlohmann::json>& existing,
                              const bundle::OutputDumpSink& sink,
                              bool engineComplete,
                              const CaseRecord& record,
                              const DumpListFacts& list);

// The result.json of one engine run.
nlohmann::json resultJson(const bundle::OutputDumpSink& sink,
                          const CaseOutcome& outcome,
                          const CaseRecord& record,
                          const DumpListFacts& list);

// Writes the engine's result.json, then case.json, which publishes the engine, under the case
// folder of `outcome.dump`. The engine is published when the run captured all its outputs
// (`sink.outputsCaptured`), whatever the grading found; the grading error is in result.json.
// Does nothing when the outcome dumped no tensor. When the case folder already holds the engine
// as published (`sink.published`), only the list provenance of case.json is updated. Throws
// bundle::DumpError for every failure.
void writeDumpManifests(const CaseOutcome& outcome,
                        const CaseRecord& record,
                        const DumpListFacts& list);

} // namespace hipdnn_integration_tests::model_runner
