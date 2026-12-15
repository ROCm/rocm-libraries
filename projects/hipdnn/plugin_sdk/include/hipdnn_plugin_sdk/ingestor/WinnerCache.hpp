// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphContentKey.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/DeviceKey.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

namespace hipdnn_plugin_sdk::ingestor
{

/// One benchmarked candidate. `packId`/`dispatchId` travel with `kernelId` as a staleness
/// cross-check: a pack can be replaced between runs, making the same id a different
/// kernel. `timeMs` is diagnostic only; times are never comparable across runs or
/// records.
struct RankedEntry
{
    DescriptorId kernelId{};
    DescriptorId packId{};
    DescriptorId dispatchId{};
    double timeMs = 0.0;
};

/// Every usable candidate in benchmarked order, best first. Failed candidates are
/// omitted rather than ranked last, so a known-broken kernel is never served as a
/// fallback.
using WinnerRecord = std::vector<RankedEntry>;

/// One slot's chosen kernel within a ProgramRecord.
struct ProgramPick
{
    std::string slot;
    DescriptorId kernelId{};
};

/// The measured winning combination of per-slot kernels for a whole program. `picks`
/// are in slot order; `timeMs` is diagnostic only, like `RankedEntry::timeMs`.
struct ProgramRecord
{
    std::vector<ProgramPick> picks;
    double timeMs = 0.0;
};

/// Graph content plus device. Knobs are absent: a knob filter narrows which candidates
/// a run considers, never what the graph computes, so runs with different filters share
/// a record, which is why the coverage gate exists.
struct WinnerKey
{
    hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphContentKey graph;
    DeviceKey device;
    /// Slot name for a per-slot record; empty for the unslotted (whole-graph) record. The
    /// explicit initializer avoids -Wmissing-field-initializers on WinnerKey{graph, device}.
    // NOLINTNEXTLINE(readability-redundant-member-init)
    std::string slot{};

    bool operator==(const WinnerKey& other) const
    {
        return device == other.device && graph == other.graph && slot == other.slot;
    }

    bool operator!=(const WinnerKey& other) const
    {
        return !(*this == other);
    }
};

struct WinnerKeyHash
{
    size_t operator()(const WinnerKey& key) const noexcept
    {
        const size_t graphHash
            = std::hash<hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphContentKey>{}(key.graph);
        const size_t deviceHash = std::hash<DeviceKey>{}(key.device);
        const size_t base
            = graphHash
              ^ (deviceHash + 0x9e3779b97f4a7c15ULL + (graphHash << 6) + (graphHash >> 2));
        if(key.slot.empty())
        {
            return base;
        }
        const size_t slotHash = std::hash<std::string>{}(key.slot);
        return base ^ (slotHash + 0x9e3779b97f4a7c15ULL + (base << 6) + (base >> 2));
    }
};

/// Why a benchmarked ranking is being written back, which is what separates the two rules
/// below: a fresh miss adopts an existing entry for the key, and a re-benchmark triggered
/// by a record that did not cover the current candidates appends a superseding line.
enum class WinnerWriteCause
{
    /// No record existed for this key when the plan was built.
    FRESH_MISS,
    /// A record existed but was not usable for the current candidate set, so it was re-measured.
    COVERAGE_REBENCHMARK,
};

namespace detail
{

/// The `(kernelId, packId, dispatchId)` triple `orderByRecord` matches on.
struct RecordedKernelKey
{
    // NOLINTBEGIN(readability-redundant-member-init)
    DescriptorId kernelId{};
    DescriptorId packId{};
    DescriptorId dispatchId{};
    // NOLINTEND(readability-redundant-member-init)

    bool operator==(const RecordedKernelKey& other) const
    {
        return kernelId == other.kernelId && packId == other.packId
               && dispatchId == other.dispatchId;
    }
};

struct RecordedKernelKeyHash
{
    size_t operator()(const RecordedKernelKey& key) const noexcept
    {
        const DescriptorIdHash hash;
        size_t seed = hash(key.kernelId);
        for(const size_t part : {hash(key.packId), hash(key.dispatchId)})
        {
            seed ^= part + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
        }
        return seed;
    }
};

inline const KernelDefinition& kernelOf(const KernelDefinition* kernel)
{
    return *kernel;
}

/// The public helpers below, over a catalog's kernel pointers.
template <typename Entry>
bool recordCoversImpl(const WinnerRecord& record, const std::vector<Entry>& kernels)
{
    if(kernels.empty())
    {
        return true;
    }
    std::unordered_set<DescriptorId, DescriptorIdHash> recorded;
    recorded.reserve(record.size());
    for(const auto& entry : record)
    {
        recorded.insert(entry.kernelId);
    }
    return std::all_of(kernels.begin(), kernels.end(), [&recorded](const Entry& kernel) {
        return recorded.find(detail::kernelOf(kernel).kernelId) != recorded.end();
    });
}

template <typename Entry>
std::vector<Entry> orderByRecordImpl(const WinnerRecord& record, const std::vector<Entry>& kernels)
{
    std::vector<Entry> ordered;
    ordered.reserve(kernels.size());
    if(record.empty() || kernels.empty())
    {
        return ordered;
    }

    std::unordered_map<detail::RecordedKernelKey, size_t, detail::RecordedKernelKeyHash> firstIndex;
    firstIndex.reserve(kernels.size());
    for(size_t index = 0; index < kernels.size(); ++index)
    {
        const auto& kernel = detail::kernelOf(kernels[index]);
        // emplace keeps the first index on a repeat, matching find_if's first hit.
        firstIndex.emplace(
            detail::RecordedKernelKey{kernel.kernelId, kernel.packId, kernel.dispatchId}, index);
    }

    for(const auto& entry : record)
    {
        const auto match = firstIndex.find(
            detail::RecordedKernelKey{entry.kernelId, entry.packId, entry.dispatchId});
        if(match != firstIndex.end())
        {
            ordered.push_back(kernels[match->second]);
        }
    }
    return ordered;
}

template <typename Entry>
std::optional<std::vector<Entry>> orderIfFullyCoveredImpl(const WinnerRecord& record,
                                                          const std::vector<Entry>& kernels)
{
    if(kernels.empty())
    {
        return std::vector<Entry>{};
    }
    if(record.size() < kernels.size())
    {
        return std::nullopt;
    }

    std::unordered_map<detail::RecordedKernelKey, size_t, detail::RecordedKernelKeyHash> indexOf;
    indexOf.reserve(kernels.size());
    for(size_t index = 0; index < kernels.size(); ++index)
    {
        const auto& kernel = detail::kernelOf(kernels[index]);
        indexOf.emplace(
            detail::RecordedKernelKey{kernel.kernelId, kernel.packId, kernel.dispatchId}, index);
    }
    // Kernels sharing one triple cannot each be ordered by any record.
    if(indexOf.size() < kernels.size())
    {
        return std::nullopt;
    }

    std::vector<bool> placed(kernels.size(), false);
    std::vector<Entry> ordered;
    ordered.reserve(kernels.size());
    for(const auto& entry : record)
    {
        const auto match = indexOf.find(
            detail::RecordedKernelKey{entry.kernelId, entry.packId, entry.dispatchId});
        if(match == indexOf.end())
        {
            continue;
        }
        if(placed[match->second])
        {
            return std::nullopt;
        }
        placed[match->second] = true;
        ordered.push_back(kernels[match->second]);
    }
    if(ordered.size() != kernels.size())
    {
        return std::nullopt;
    }
    return ordered;
}

} // namespace detail

/// Does @p record carry a measurement for every kernel in @p kernels? One-directional:
/// entries in @p record absent from @p kernels do not fail coverage. Production
/// decisions go through `orderIfFullyCovered` below, not this directly.
///
/// Linear in `record.size() + kernels.size()`: the record's ids are hashed once rather
/// than scanned per kernel, since a record can cover tens of thousands of candidates.
inline bool recordCovers(const WinnerRecord& record,
                         const std::vector<const KernelDefinition*>& kernels)
{
    return detail::recordCoversImpl(record, kernels);
}

/// Reorders @p kernels into @p record's ranked order, dropping any kernel the record
/// does not carry and any entry whose `packId`/`dispatchId` no longer agree (distinct
/// from `recordCovers`'s coverage check). An empty result means the caller falls back.
///
/// Each record entry resolves to the FIRST kernel in @p kernels carrying its triple, and
/// an entry repeated in the record repeats its kernel, exactly as a linear scan per entry
/// would; the kernels are indexed once so the whole call is linear rather than quadratic.
inline std::vector<const KernelDefinition*>
    orderByRecord(const WinnerRecord& record, const std::vector<const KernelDefinition*>& kernels)
{
    return detail::orderByRecordImpl(record, kernels);
}

/// Returns @p record's order over @p kernels only when the record orders every kernel
/// exactly once on its full `(kernelId, packId, dispatchId)` triple; nullopt otherwise. An
/// accepted ordering is therefore a permutation of @p kernels in the record's ranked order,
/// equal to `orderByRecord`'s result. Record entries no kernel carries (other kernels, or a
/// kernelId whose pack or dispatch has moved) are skipped. The record declines when a kernel
/// is left unplaced, so a kernel whose only entry is stale declines the whole record rather
/// than serving what still resolves.
///
/// A repeated entry for a kernel declines, and so do kernels sharing one triple, since no
/// record can order each of them. An empty @p kernels yields an engaged empty ordering. The
/// call builds one hash map over @p kernels and makes one pass over @p record.
inline std::optional<std::vector<const KernelDefinition*>>
    orderIfFullyCovered(const WinnerRecord& record,
                        const std::vector<const KernelDefinition*>& kernels)
{
    return detail::orderIfFullyCoveredImpl(record, kernels);
}

} // namespace hipdnn_plugin_sdk::ingestor

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
