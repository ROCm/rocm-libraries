// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "cache/CacheStore.hpp"
#include "cache/UnifiedCache.hpp"

#include <cstdint>
#include <memory>
#include <vector>

/// @file StoreMerge.hpp
/// @brief Merging one record into a store through a merge rule, shared by L1 writes, the
/// runtime writer and the maintenance calls (RFC 0026 §7.4, §8.6).
namespace hipdnn_backend::cache::detail
{

/// What one merge into a store did.
struct MergeOutcome
{
    StoreStatus status = StoreStatus::FAILED;
    /// The merged record was written.
    bool replaced = false;
    /// The merged record exceeded the namespace limit and was dropped.
    bool oversized = false;
    /// The merged record could not be framed and was dropped.
    bool framingFailed = false;
    bool keptUnreadableExisting = false;
    uint64_t framedBytes = 0;
    /// What the store now holds for the key: the merged record, or the existing one if kept.
    std::shared_ptr<const std::vector<uint8_t>> finalValue;
};

/// Merges @p value into @p store through @p rule (§7.4): as one step on a store with atomic
/// merge, else by reading and then writing (§8.3). A record that cannot be read is not treated
/// as absent, or the rule would overwrite a record it never saw. A merged record over @p limit
/// bytes is not stored.
MergeOutcome mergeIntoStore(ICacheStore& store,
                            const CacheAddress& address,
                            const NamespaceSpec& spec,
                            ConstBytes key,
                            ConstBytes value,
                            const RecordMergeRule& rule,
                            uint64_t limit);

} // namespace hipdnn_backend::cache::detail
