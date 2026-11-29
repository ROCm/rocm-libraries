// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <filesystem>
#include <iosfwd>
#include <optional>
#include <string>
#include <vector>

#include "model-runner/Model.hpp"

namespace hipdnn_integration_tests::model_runner
{

// A [[defect_skips]] entry that matched a case.
struct SkipHit
{
    std::string ticket;
    std::string cause;
    std::string reason;
};

namespace detail
{

struct SkipTerm
{
    int axis = -1;
    bool negated = false;
    std::vector<bool> marked;
};

struct ResolvedSkip
{
    SkipHit hit;
    std::vector<std::string> archs;
    std::vector<std::string> platforms;
    std::vector<SkipTerm> terms;
    // False when a 'when' key is not an axis of the model; the entry then matches no case.
    bool appliesToModel = true;
};

} // namespace detail

// The model runner settings of one engine TOML for one operation: the base of the run and the
// [[defect_skips]] entries, resolved against the model.
class EngineConfig
{
public:
    // No TOML: the plain base and no skips.
    EngineConfig() = default;

    // Reads [model_runner.<op>] and [[defect_skips]] of `toml`. A 'when' key that is not an axis
    // of the model makes its entry match no case, and `warnings` gets one line for it. Throws
    // std::runtime_error for a load error, an unknown base or a value that the axis does not hold.
    EngineConfig(const std::filesystem::path& toml,
                 const Model& model,
                 const std::string& op,
                 std::ostream& warnings);

    // The base name for Model::baseCase(); empty for the plain base.
    const std::string& base() const;

    // The first entry that matches the case on this architecture and platform.
    std::optional<SkipHit>
        findSkip(const Case& c, const std::string& arch, const std::string& platform) const;

private:
    std::string _base;
    std::vector<detail::ResolvedSkip> _skips;
};

namespace detail
{

// True when the case holds each term's axis with a marked value (or, for a negated term, with
// an unmarked value). A term on an axis that the case does not hold never matches.
bool skipTermsHold(const std::vector<SkipTerm>& terms, const Case& c);

} // namespace detail

} // namespace hipdnn_integration_tests::model_runner
