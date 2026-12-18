// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

#include "model-runner/Model.hpp"
#include "model-runner/Positions.hpp"
#include "model-runner/detail/Sampler.hpp"

namespace hipdnn_integration_tests::model_runner
{

// Computes fuzz case i directly from (model, seed, i), so any case costs the same to reach.
class FuzzSampler
{
public:
    explicit FuzzSampler(const Model& model);

    // Writes case i of the seed to `out`.
    void caseAt(std::uint64_t seed, std::uint64_t i, Case& out) const;

    // Writes the case at position i of the seed, drawn again from the same seeded stream until
    // it costs at most `limit`. Returns false when no draw in the first `maxDraws` does. The model
    // must have a cost.
    bool caseAtWithin(std::uint64_t seed,
                      std::uint64_t i,
                      std::uint64_t limit,
                      std::uint64_t maxDraws,
                      Case& out) const;

private:
    detail::Sampler _sampler;
};

enum class DataMode
{
    Normal,
    // A few elements of each floating-point input hold NaN, +infinity or -infinity.
    NanInf
};

// "normal" or "nan-inf"; std::nullopt for another text.
std::optional<DataMode> parseDataMode(std::string_view text);

const char* dataModeName(DataMode mode);

// Parses "k/n" with k < n. Throws std::invalid_argument for another text.
ShardSpec parseSplit(const std::string& text);

// "k/n".
std::string splitText(const ShardSpec& split);

// The progress of one fuzz run. The first nine fields identify the run.
struct FuzzState
{
    std::string op;
    std::uint64_t seed = 0;
    std::string fingerprint;
    DataMode dataMode = DataMode::Normal;
    ShardSpec split;
    std::string engine;
    // The --data-seed value: it sets the input data and the non-finite positions.
    std::uint64_t dataSeed = 0;
    // "gpu" or "cpu".
    std::string oracle;
    // The --nan-inf-one-element value.
    bool nanInfOneElement = false;
    // First position of the run.
    std::uint64_t start = 0;
    // One past the last position of the run; std::nullopt for a run with no end.
    std::optional<std::uint64_t> end;
    // The highest finished position. All selected positions from `start` up to it are finished.
    std::optional<std::uint64_t> lastFinished;

    // The position a resumed run starts at.
    std::uint64_t resumePosition() const
    {
        return lastFinished.has_value() ? *lastFinished + 1 : start;
    }
};

// One "name=value" line per field.
std::string formatFuzzState(const FuzzState& state);

// Throws std::runtime_error for a missing, unknown or malformed field. `where` names the source.
FuzzState parseFuzzState(const std::string& text, const std::string& where);

// Throws std::runtime_error when the file cannot be read or parsed.
FuzzState loadFuzzState(const std::filesystem::path& file);

// Writes <file>.tmp and renames it over `file`, so a reader always sees one complete state.
// Throws std::runtime_error on a write error.
void saveFuzzState(const FuzzState& state, const std::filesystem::path& file);

// Describes the first identifying field that differs between a saved state and a run.
// Empty when the run continues the saved one.
std::string fuzzStateConflict(const FuzzState& saved, const FuzzState& run);

// Drops the case lines of a fuzz records file whose position is past `lastFinished`, and a last
// line without a newline. A run that stops after a record and before its state update leaves
// such lines. Header lines stay. A missing file drops nothing. Returns the number of dropped
// lines. Throws std::runtime_error on a write error.
std::size_t trimFuzzRecords(const std::filesystem::path& file,
                            const std::optional<std::uint64_t>& lastFinished);

// mr-fuzz-<op>-<engine>-<data mode>-s<seed>-<k>of<n>.state, relative to the current
// directory. Each character outside [A-Za-z0-9_.-] becomes '_'.
std::filesystem::path defaultFuzzStatePath(const std::string& op,
                                           const std::string& engine,
                                           DataMode dataMode,
                                           std::uint64_t seed,
                                           const ShardSpec& split);

} // namespace hipdnn_integration_tests::model_runner
