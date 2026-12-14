// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "model-runner/Model.hpp"
#include "model-runner/Positions.hpp"

namespace hipdnn_integration_tests::model_runner
{

// Bump this value whenever generator output for an unchanged model changes.
inline constexpr std::uint64_t GENERATOR_VERSION = 6;

// An engine that must accept a pin, optionally restricted to specific GPUs and/or platforms. An
// empty gpus list means every GPU; an empty platforms list means every platform.
struct PinEngine
{
    std::string engine;
    std::vector<std::string> gpus;
    std::vector<std::string> platforms;
};

// A hand-written case that a tier and every higher tier run.
struct Pin
{
    std::string id;
    std::size_t tier = 0;
    std::string reason;
    // True when the pin is an exact case of a real model.
    bool realModel = false;
    // Engines that must accept the pin.
    std::vector<PinEngine> engines;
    Case values;
    // The pin's own input ranges by tensor id, as compact JSON with sorted keys. Empty when the
    // pin sets none. A fill profile that the pin names is part of `values`, not of this map.
    FillRecipes fill;
};

// Reads <dir>/pins.yaml; no file gives no pins. Partial pins take plain-base values.
std::vector<Pin> loadPins(const Model& model, const std::filesystem::path& dir);

// Parses pins.yaml text. `where` names the source in error messages.
std::vector<Pin> parsePins(const Model& model, const std::string& text, const std::string& where);

// The indices into `pins` of the pins that run for `tier`: the pins of the tier and the tiers
// below it, or with `increment` only the pins of the tier itself.
std::vector<std::size_t>
    pinsOfTier(const std::vector<Pin>& pins, std::string_view tier, bool increment);

// True when `pin` requires `engine` to accept its case on `gpu` and `platform`.
bool pinNamesEngine(const Pin& pin,
                    const std::string& engine,
                    const std::string& gpu,
                    const std::string& platform);

// FNV-1a-64 over the model file bytes, continued over GENERATOR_VERSION as decimal text.
std::uint64_t modelFingerprint(const std::string& modelBytes);

// The bytes that the fingerprint covers: <dir>/model.yaml, the shape group file when the model
// names one, then model.graph-template.json and pins.yaml when they exist. Each file is preceded
// by a "#file <name>" line and has every carriage return removed.
std::string fingerprintBytes(const Model& model, const std::filesystem::path& dir);

// Throws std::runtime_error when <dir>/fingerprint.txt does not hold the fingerprint of
// fingerprintBytes(), or when the model's generator_version is not GENERATOR_VERSION.
void checkFingerprint(const Model& model, const std::filesystem::path& dir);

// The generated positions of one run.
class RunSequence
{
public:
    // Generated positions of the tier (with `increment`, only those from `start`, the position
    // where the tier starts at run time). Without `start`, the tier starts at the count of the
    // tier below. When `selection` reaches past the tier, the range is long enough for the
    // selection. A list of positions ends at its last position that the run can reach; a start
    // and a count wrap modulo 2^64.
    RunSequence(const Model& model,
                std::string_view tier,
                bool increment,
                const Selection& selection,
                std::optional<std::uint64_t> start = std::nullopt);

    const PositionRange& generated() const
    {
        return _generated;
    }

private:
    PositionRange _generated;
};

} // namespace hipdnn_integration_tests::model_runner
