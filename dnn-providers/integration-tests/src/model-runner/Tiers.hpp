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
};

// Reads <dir>/pins.yaml; no file gives no pins. Partial pins take plain-base values.
std::vector<Pin> loadPins(const Model& model, const std::filesystem::path& dir);

// Parses pins.yaml text. `where` names the source in error messages.
std::vector<Pin> parsePins(const Model& model, const std::string& text, const std::string& where);

// Removes the pins that `mode` does not keep: Real keeps the pins with real_model, Synthetic
// keeps the others, All keeps every pin.
void keepPinsFor(std::vector<Pin>& pins, ShapesMode mode);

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

// The positions of one run: generated positions, then pins.
class RunSequence
{
public:
    // Generated positions of the tier (with `increment`, only those from `start`, the position
    // where the tier starts at run time), then the pins of the tier and the tiers below it (with
    // `increment`, only the tier's own pins). Without `start`, the tier starts at the count of the
    // tier below. When `selection` reaches past the generated block, the sequence is generated
    // positions only, long enough for the selection.
    RunSequence(const Model& model,
                const std::vector<Pin>& pins,
                std::string_view tier,
                bool increment,
                const Selection& selection,
                std::optional<std::uint64_t> start = std::nullopt);

    std::uint64_t size() const
    {
        return (_generated.end - _generated.begin) + _pins.size();
    }

    const PositionRange& generated() const
    {
        return _generated;
    }

    // The generated position of sequence position j, or std::nullopt for a pin.
    std::optional<std::uint64_t> generatedPosition(std::uint64_t j) const;

    // The pin index of sequence position j. Only valid when generatedPosition(j) is empty.
    std::size_t pinIndex(std::uint64_t j) const;

private:
    PositionRange _generated;
    std::vector<std::size_t> _pins;
};

} // namespace hipdnn_integration_tests::model_runner
