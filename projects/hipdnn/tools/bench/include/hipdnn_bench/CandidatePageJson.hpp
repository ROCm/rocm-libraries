// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn_bench/CsvOutput.hpp>
#include <hipdnn_frontend/EngineQueryTypes.hpp>
#include <hipdnn_frontend/autotune/AutotuneTypes.hpp>
#include <hipdnn_tools/GraphContentKey.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

/// @file CandidatePageJson.hpp
/// @brief How the bench names a graph, and the JSON a catalog enumeration or sweep prints.
namespace hipdnn_bench
{

using hipdnn_tools::graphContentKey;

/// A knob tuple as a JSON object of knob name to value.
inline nlohmann::json
    knobJson(const std::map<hipdnn_frontend::KnobType_t, hipdnn_frontend::KnobValueVariant>& knobs)
{
    nlohmann::json result = nlohmann::json::object();
    for(const auto& entry : knobs)
    {
        std::visit([&result, &entry](const auto& value) { result[entry.first] = value; },
                   entry.second);
    }
    return result;
}

/// One slot's kernel inside a slotted candidate (RFC 0021 §5).
struct SlotKernel
{
    std::string slot;
    std::string kernelId;
};

/// A slotted engine's composite candidate id, `prep=<id>|dkdv=<id>|dq=<id>`, split into its
/// slots in id order. The id of an unslotted candidate is a bare kernel id (a UUID carries no
/// `=`), which yields no slots. An id that starts like a composite and is malformed throws.
inline std::vector<SlotKernel> slotKernels(const std::string& candidateId)
{
    std::vector<SlotKernel> kernels;
    if(candidateId.find('=') == std::string::npos)
    {
        return kernels;
    }
    size_t begin = 0;
    while(begin <= candidateId.size())
    {
        const auto end = std::min(candidateId.find('|', begin), candidateId.size());
        const auto part = candidateId.substr(begin, end - begin);
        const auto equals = part.find('=');
        if(equals == std::string::npos || equals == 0 || equals + 1 == part.size())
        {
            throw std::runtime_error("malformed composite candidate id '" + candidateId + "'");
        }
        kernels.push_back({part.substr(0, equals), part.substr(equals + 1)});
        begin = end + 1;
    }
    return kernels;
}

/// The slotted candidates of a sweep's catalog, each marked with the slots whose training rows
/// it belongs to (RFC 0021 §7).
///
/// A slot's reference pick is its first kernel in kernel-id order within the catalog. A
/// candidate is a training row of slot S when every other slot holds its reference pick, so the
/// reference program (every slot at its pick) belongs to all slots and a candidate that varies
/// two or more slots to none. The pick is not the runtime's reference (plan-build order); the
/// two agree under the separability assumption (RFC 0021 §11).
struct SlotReferences
{
    /// Slot names in slot order; empty when the catalog is not slotted.
    std::vector<std::string> slots;
    /// Per candidate, in catalog order, the slots it is a training row of.
    std::vector<std::vector<std::string>> marks;
    /// The catalog index of the reference program.
    size_t program = 0;
};

inline SlotReferences slotReferences(const std::vector<std::string>& candidateIds)
{
    std::vector<std::vector<SlotKernel>> parsed;
    parsed.reserve(candidateIds.size());
    for(const auto& id : candidateIds)
    {
        parsed.push_back(slotKernels(id));
    }
    SlotReferences references;
    if(parsed.empty() || parsed.front().empty())
    {
        if(std::any_of(
               parsed.begin(), parsed.end(), [](const auto& kernels) { return !kernels.empty(); }))
        {
            throw std::runtime_error("a catalog mixes slotted and unslotted candidate ids");
        }
        return references;
    }
    for(const auto& kernel : parsed.front())
    {
        references.slots.push_back(kernel.slot);
    }
    // Kernel ids are lowercase fixed-width UUID text, so text order is the runtime's byte order.
    std::vector<std::string> picks(references.slots.size());
    for(const auto& kernels : parsed)
    {
        if(kernels.size() != references.slots.size())
        {
            throw std::runtime_error("candidates of one catalog name different slots");
        }
        for(size_t slot = 0; slot < kernels.size(); ++slot)
        {
            if(kernels[slot].slot != references.slots[slot])
            {
                throw std::runtime_error("candidates of one catalog name different slots");
            }
            if(picks[slot].empty() || kernels[slot].kernelId < picks[slot])
            {
                picks[slot] = kernels[slot].kernelId;
            }
        }
    }
    bool found = false;
    references.marks.reserve(parsed.size());
    for(size_t index = 0; index < parsed.size(); ++index)
    {
        std::vector<std::string> varying;
        for(size_t slot = 0; slot < picks.size(); ++slot)
        {
            if(parsed[index][slot].kernelId != picks[slot])
            {
                varying.push_back(references.slots[slot]);
            }
        }
        if(varying.empty())
        {
            references.program = index;
            found = true;
            references.marks.push_back(references.slots);
        }
        else if(varying.size() == 1)
        {
            references.marks.push_back(std::move(varying));
        }
        else
        {
            references.marks.emplace_back();
        }
    }
    if(!found)
    {
        throw std::runtime_error("the catalog does not contain its reference program; "
                                 "a slotted catalog is the product of its slots' kernels");
    }
    return references;
}

inline std::map<hipdnn_frontend::KnobType_t, hipdnn_frontend::KnobValueVariant>
    toVariantKnobs(const std::vector<hipdnn_frontend::KnobSetting>& configuration)
{
    std::map<hipdnn_frontend::KnobType_t, hipdnn_frontend::KnobValueVariant> knobs;
    for(const auto& setting : configuration)
    {
        knobs.emplace(setting.knobId(), setting.value());
    }
    return knobs;
}

/// Whether a slotted sweep's reference program (@p references.program in @p catalog) produced a
/// measurement in @p results: present, succeeded, and timed at least once. Every slot ranker
/// trains against the other slots' reference kernels, so a sweep without it is unusable.
inline bool referenceProgramTimed(const std::vector<hipdnn_frontend::AutotuneResult>& results,
                                  const hipdnn_frontend::EngineCandidatePage& catalog,
                                  const SlotReferences& references)
{
    const auto& program = catalog.candidates.at(references.program);
    const auto timed = std::find_if(
        results.begin(), results.end(), [&](const hipdnn_frontend::AutotuneResult& result) {
            return toVariantKnobs(result.knobSettings) == program.variant.knobSettings;
        });
    return timed != results.end() && timed->succeeded && timed->iterationsRun != 0;
}

/// The `slot_reference` column's text: the slot names joined by `|`, empty for a row that is
/// no slot's training row.
inline std::string slotReferenceText(const std::vector<std::string>& marks)
{
    std::string text;
    for(const auto& slot : marks)
    {
        text += (text.empty() ? "" : "|") + slot;
    }
    return text;
}

/// A measured configuration's catalog candidate and its `slot_reference` text (empty for an
/// unslotted catalog). The marks are per catalog position, so the candidate is found by its
/// knob tuple in @p catalog, never by the result's own position.
struct MeasuredCandidate
{
    const hipdnn_frontend::EngineCandidate* candidate;
    std::optional<std::string> slotReference;
};

/// Empty when @p knobs match no enrolled candidate.
inline std::optional<MeasuredCandidate> measuredCandidate(
    const hipdnn_frontend::EngineCandidatePage& catalog,
    const SlotReferences& references,
    const std::map<hipdnn_frontend::KnobType_t, hipdnn_frontend::KnobValueVariant>& knobs)
{
    const auto found
        = std::find_if(catalog.candidates.begin(),
                       catalog.candidates.end(),
                       [&knobs](const auto& item) { return item.variant.knobSettings == knobs; });
    if(found == catalog.candidates.end())
    {
        return std::nullopt;
    }
    if(references.slots.empty())
    {
        return MeasuredCandidate{&*found, std::nullopt};
    }
    return MeasuredCandidate{&*found,
                             slotReferenceText(references.marks.at(static_cast<size_t>(
                                 std::distance(catalog.candidates.begin(), found))))};
}

/// The slot references of a sweep of @p catalog. Only a sweep of a descriptor engine can be
/// slotted: any other engine's ids are opaque. Empty when not slotted.
inline SlotReferences sweepSlotReferences(bool sweep,
                                          const hipdnn_frontend::EngineCandidatePage& catalog)
{
    if(!sweep || catalog.engineDescriptorId.empty())
    {
        return {};
    }
    std::vector<std::string> candidateIds;
    candidateIds.reserve(catalog.candidates.size());
    for(const auto& candidate : catalog.candidates)
    {
        candidateIds.push_back(candidate.id);
    }
    return slotReferences(candidateIds);
}

/// Why a run without `--sweep` cannot proceed, or empty when it can: it times one candidate,
/// so @p pinned must be the complete knob tuple of the catalog's only candidate.
inline std::optional<std::string> singleRunRefusal(
    bool sweep,
    const hipdnn_frontend::EngineCandidatePage& catalog,
    const std::map<hipdnn_frontend::KnobType_t, hipdnn_frontend::KnobValueVariant>& pinned)
{
    if(sweep
       || (catalog.candidates.size() == 1
           && catalog.candidates.front().variant.knobSettings == pinned))
    {
        return std::nullopt;
    }
    return "--json timing requires a complete explicit candidate knob tuple "
           "(or --sweep for all matched candidates)";
}

/// Why a slotted sweep's @p results are unusable, or empty when @p references is not slotted
/// or its reference program timed (@ref referenceProgramTimed). There is no fallback to another
/// kernel: it would train against a different reference than the rows say, and dropping the
/// rows would lose them silently.
inline std::optional<std::string>
    referenceProgramFailure(const std::vector<hipdnn_frontend::AutotuneResult>& results,
                            const hipdnn_frontend::EngineCandidatePage& catalog,
                            const SlotReferences& references)
{
    if(references.slots.empty() || referenceProgramTimed(results, catalog, references))
    {
        return std::nullopt;
    }
    return "Slotted sweep failed: the reference program '"
           + catalog.candidates[references.program].id
           + "' (every slot at its first kernel in kernel-id order) did not time, "
             "so a reference kernel failed to launch. Slot rankers train on rows "
             "where the other slots hold their reference kernels; there is no "
             "fallback and no row is dropped, so fix or remove that kernel.";
}

/// The CSV columns a slotted engine adds after the knobs: the composite id carries every
/// slot's kernel id, and the marker says which slots' training rows the row is. None when
/// not slotted.
inline std::vector<std::string> slotColumnNames(const SlotReferences& references)
{
    return references.slots.empty() ? std::vector<std::string>{}
                                    : std::vector<std::string>{"kernel", "slot_reference"};
}

/// The values of @ref slotColumnNames for the configuration @p knobs, in that order. Empty
/// when not slotted; nullopt when @p knobs match no enrolled candidate.
inline std::optional<std::vector<std::string>> slotColumnValues(
    const hipdnn_frontend::EngineCandidatePage& catalog,
    const SlotReferences& references,
    const std::map<hipdnn_frontend::KnobType_t, hipdnn_frontend::KnobValueVariant>& knobs)
{
    if(references.slots.empty())
    {
        return std::vector<std::string>{};
    }
    const auto measured = measuredCandidate(catalog, references, knobs);
    if(!measured)
    {
        return std::nullopt;
    }
    return std::vector<std::string>{measured->candidate->id, *measured->slotReference};
}

/// @p page as JSON, naming the graph by @p graphKey (@ref graphContentKey) and the id it
/// carries, @p graphId. A descriptor engine's page (non-empty `engineDescriptorId`) also names
/// each candidate's slot kernels; the ids of any other engine are opaque and never parsed.
inline nlohmann::json pageJson(const hipdnn_frontend::EngineCandidatePage& page,
                               const std::string& graphKey,
                               const std::string& graphId)
{
    const bool descriptor = !page.engineDescriptorId.empty();
    nlohmann::json candidates = nlohmann::json::array();
    for(const auto& candidate : page.candidates)
    {
        nlohmann::json entry = {{"id", candidate.id},
                                {"knob_settings", knobJson(candidate.variant.knobSettings)},
                                {"kernel_features", candidate.kernelFeatures}};
        // A slotted candidate also names each slot's kernel, in slot order; an unslotted one
        // carries no `slot_kernels`.
        if(const auto kernels = descriptor ? slotKernels(candidate.id) : std::vector<SlotKernel>{};
           !kernels.empty())
        {
            nlohmann::json named = nlohmann::json::array();
            for(const auto& kernel : kernels)
            {
                named.push_back({{"slot", kernel.slot}, {"kernel", kernel.kernelId}});
            }
            entry["slot_kernels"] = std::move(named);
        }
        candidates.push_back(std::move(entry));
    }
    return {{"engine_id", page.engineId},
            {"graph_key", graphKey},
            {"graph_id", graphId},
            {"engine_name", page.engineName},
            {"engine_descriptor_id", page.engineDescriptorId},
            {"device_id", page.deviceId},
            {"device_arch", page.deviceArch},
            {"problem_features", page.problemFeatures},
            {"device_features", page.deviceFeatures},
            {"feature_semantics_revision",
             page.featureSemanticsRevision ? nlohmann::json(*page.featureSemanticsRevision)
                                           : nlohmann::json(nullptr)},
            {"candidates", std::move(candidates)},
            {"total_count", page.totalCount},
            {"offset", page.offset},
            {"next_offset",
             page.nextOffset ? nlohmann::json(*page.nextOffset) : nlohmann::json(nullptr)}};
}

/// One `results[]` entry of a `--sweep --json` response: the candidate, its knobs and kernel
/// features, then its outcome. `is_valid` means measured, never numerically correct; an
/// untimed candidate has null timings, since a zero would read as a measurement. A slotted
/// sweep passes the entry's @p slotReference (@ref slotReferenceText); an unslotted one omits it
/// and the entry has no `slot_reference` key.
inline nlohmann::json sweepResultJson(const std::string& candidateId,
                                      const nlohmann::json& knobs,
                                      const nlohmann::json& kernelFeatures,
                                      const CandidateOutcome& outcome,
                                      const std::optional<std::string>& slotReference
                                      = std::nullopt)
{
    const bool timed = outcome.succeeded && outcome.iterationsRun > 0;
    const auto timing = [timed](float milliseconds) {
        return timed ? nlohmann::json(milliseconds) : nlohmann::json(nullptr);
    };
    nlohmann::json entry = {{"candidate_id", candidateId},
                            {"knob_settings", knobs},
                            {"kernel_features", kernelFeatures},
                            {"rank", outcome.rank},
                            {"succeeded", outcome.succeeded},
                            {"is_valid", timed},
                            {"numerically_valid", outcome.numericallyValid},
                            {"validation", outcome.validation},
                            {"skip_reason", skipReason(outcome.succeeded, outcome.iterationsRun)},
                            {"min_time_ms", timing(outcome.minTimeMs)},
                            {"avg_time_ms", timing(outcome.avgTimeMs)},
                            {"robust_time_ms", timing(outcome.robustTimeMs)},
                            {"stddev_ms", timing(outcome.stddevMs)},
                            {"iterations", outcome.iterationsRun},
                            {"converged", outcome.converged},
                            {"workspace_bytes", outcome.workspaceBytes}};
    if(slotReference)
    {
        entry["slot_reference"] = *slotReference;
    }
    return entry;
}

/// The `results[]` entry (@ref sweepResultJson) of the configuration @p knobs, with the
/// `slot_reference` of a slotted sweep. Empty when @p knobs match no enrolled candidate.
inline std::optional<nlohmann::json> measuredResultJson(
    const hipdnn_frontend::EngineCandidatePage& catalog,
    const SlotReferences& references,
    const std::map<hipdnn_frontend::KnobType_t, hipdnn_frontend::KnobValueVariant>& knobs,
    const CandidateOutcome& outcome)
{
    const auto measured = measuredCandidate(catalog, references, knobs);
    if(!measured)
    {
        return std::nullopt;
    }
    return sweepResultJson(measured->candidate->id,
                           knobJson(knobs),
                           measured->candidate->kernelFeatures,
                           outcome,
                           measured->slotReference);
}

} // namespace hipdnn_bench
