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

// The tolerance of a [[tolerance_overrides]] entry that matched a case.
struct ToleranceHit
{
    float atol = 0.0F;
    float rtol = 0.0F;
};

namespace detail
{

struct SkipTerm
{
    int axis = -1;
    bool negated = false;
    std::vector<bool> marked;
};

// Where an entry applies: architecture and platform lists and the resolved 'when' terms.
struct ResolvedScope
{
    std::vector<std::string> archs;
    std::vector<std::string> platforms;
    std::vector<SkipTerm> terms;
    // False when a 'when' key is not an axis of the model; the entry then matches no case.
    bool appliesToModel = true;
};

struct ResolvedSkip
{
    SkipHit hit;
    ResolvedScope scope;
};

struct ResolvedTolerance
{
    std::vector<std::string> filters;
    std::vector<std::string> tensors;
    ToleranceHit hit;
    ResolvedScope scope;
};

} // namespace detail

// The model runner settings of one engine TOML for one operation: the base of the run and the
// [[defect_skips]] entries, resolved against the model.
class EngineConfig
{
public:
    // No TOML: the plain base and no skips.
    EngineConfig() = default;

    // Reads [model_runner.<op>], [[defect_skips]] and [[tolerance_overrides]] of `toml`. A
    // 'when' key that is not an axis of the model makes its entry match no case, and `warnings`
    // gets one line for it. Throws std::runtime_error for a load error, an unknown base or a
    // value that the axis does not hold.
    EngineConfig(const std::filesystem::path& toml,
                 const Model& model,
                 const std::string& op,
                 std::ostream& warnings);

    // The base name for Model::baseCase(); empty for the plain base.
    const std::string& base() const;

    // The first entry that matches the case on this architecture and platform.
    std::optional<SkipHit>
        findSkip(const Case& c, const std::string& arch, const std::string& platform) const;

    // The last [[tolerance_overrides]] entry, in file order, that applies to the operation, holds
    // for the case on this architecture and platform, either has no 'filters' or has one that
    // globs `testName`, and has no 'tensors', an empty one, or one that globs `tensorLabel`, the
    // label of one output tensor. Each output tensor is looked up on its own.
    std::optional<ToleranceHit> findTolerance(const std::string& testName,
                                              const std::string& tensorLabel,
                                              const Case& c,
                                              const std::string& arch,
                                              const std::string& platform) const;

private:
    std::string _base;
    std::vector<detail::ResolvedSkip> _skips;
    std::vector<detail::ResolvedTolerance> _tolerances;
};

namespace detail
{

// True when the case holds each term's axis with a marked value (or, for a negated term, with
// an unmarked value). A term on an axis that the case does not hold never matches.
bool skipTermsHold(const std::vector<SkipTerm>& terms, const Case& c);

} // namespace detail

} // namespace hipdnn_integration_tests::model_runner
