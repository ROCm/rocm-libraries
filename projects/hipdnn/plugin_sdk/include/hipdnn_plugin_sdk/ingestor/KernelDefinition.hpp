// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>

namespace hipdnn_plugin_sdk::ingestor
{

struct KernelDefinition;

/// A pack's own decoding of one kernel's metadata, computed once when the engine's state
/// manager is built rather than on every graph. A pack registers one under the symbol of a
/// kernel-scoped matcher it declares (NativeHooks.hpp); its matcher, score and candidate
/// filter then read `KernelDefinition::prepared` instead of parsing the metadata map
/// again. Returns null when it has nothing to precompute. Must not throw.
using KernelPrepareFn = std::shared_ptr<const void> (*)(const KernelDefinition&);

/// One kernel an engine can dispatch. KernelIngestorStateManager owns every definition
/// in an immutable set; catalogs and rankings reference them by pointer, valid for the
/// manager's lifetime. Every Catalog the state manager hands out points at its own
/// immutable definitions, never a reference into a mutable cache.
struct KernelDefinition
{
    DescriptorId kernelId{};
    DescriptorId packId{};
    DescriptorId dispatchId{}; ///< Denormalized from the pack for direct lookup.
    KernelSource source;
    MetadataValues metadata;
    int64_t priority = 0;
    /// Devices this kernel runs on, already resolved: its own list when it declared one,
    /// otherwise the pack's. Empty means every device, which is also what an unrestricted
    /// kernel of an unrestricted pack gets. Read at match time, so one pack can hold an
    /// implementation per capability -- an MFMA build beside a portable one.
    std::vector<std::string> arch;
    /// Copied from KernelDescriptor::originDirectory; `source.library` is relative to it,
    /// so an adapter needs both to name a file.
    std::filesystem::path originDirectory;
    /// The kernel's authored name, carried so a dispatch-time diagnostic can name the
    /// descriptor the way the loader does.
    std::string name;
    /// Copied from KernelDescriptor::treeRoot: the descriptor tree originDirectory was
    /// found under, which is the boundary `source.library` may not resolve outside of.
    ///
    /// Appended rather than placed beside originDirectory deliberately. The two are the
    /// same type, and `name` between them is a std::string that converts implicitly to
    /// path, so inserting a path field there would silently rebind every positional
    /// initializer after it while still compiling -- the exact hazard the assertion below
    /// exists to catch.
    std::filesystem::path treeRoot;
    /// Copied from KernelDescriptor::sources: the launches of a multi-launch kernel, keyed
    /// by launch name, in place of `source`. Empty for a single-launch kernel. Appended for
    /// the same reason as treeRoot. A native handler reaches one entry through the
    /// provider's launchKernelDefinition(), which returns a single-launch definition.
    std::map<std::string, KernelSource> sources;
    /// What `preparedBy` computed from this definition when the state manager was built;
    /// null when the kernel's pack registers no KernelPrepareFn, and for a definition
    /// built anywhere else (a test, a restored plan). Shared and immutable, so copying a
    /// definition copies a pointer. A reader checks `preparedBy` against its own function
    /// before trusting the payload's type, and decodes the metadata itself otherwise.
    std::shared_ptr<const void> prepared;
    KernelPrepareFn preparedBy = nullptr;
    /// The compiled launch of the pack's UDD when it is declarative, set by the state
    /// manager for every kernel of such a pack; null for a native UDD. The handler under
    /// DECLARATIVE_LAUNCH_SYMBOL evaluates it. Shared and immutable, so a plan that copies
    /// the definition carries the launch with it. Appended after the prepared fields so a
    /// thirteen-initializer builder written against an earlier SDK keeps its meaning.
    /// Introduced in hipdnn_plugin_sdk 1.2.0.
    std::shared_ptr<const CompiledLaunch> launch = nullptr;

    std::optional<MetadataValue> tryGetMetadata(const std::string& field) const
    {
        const auto it = metadata.find(field);
        if(it == metadata.end())
        {
            return std::nullopt;
        }
        return it->second;
    }

    /// @throws std::out_of_range if absent, std::invalid_argument if a different
    ///         alternative is held. getStringMetadata/getIntListMetadata throw on
    ///         the same terms.
    int64_t getIntMetadata(const std::string& field) const
    {
        const auto it = metadata.find(field);
        if(it == metadata.end())
        {
            throw std::out_of_range("kernel '" + toString(kernelId) + "' has no metadata field '"
                                    + field + "'");
        }
        const auto* value = std::get_if<int64_t>(&it->second);
        if(value == nullptr)
        {
            throw std::invalid_argument("metadata field '" + field + "' of kernel '"
                                        + toString(kernelId) + "' is not an integer");
        }
        return *value;
    }

    const std::string& getStringMetadata(const std::string& field) const
    {
        const auto it = metadata.find(field);
        if(it == metadata.end())
        {
            throw std::out_of_range("kernel '" + toString(kernelId) + "' has no metadata field '"
                                    + field + "'");
        }
        const auto* value = std::get_if<std::string>(&it->second);
        if(value == nullptr)
        {
            throw std::invalid_argument("metadata field '" + field + "' of kernel '"
                                        + toString(kernelId) + "' is not a string");
        }
        return *value;
    }

    const std::vector<int64_t>& getIntListMetadata(const std::string& field) const
    {
        const auto it = metadata.find(field);
        if(it == metadata.end())
        {
            throw std::out_of_range("kernel '" + toString(kernelId) + "' has no metadata field '"
                                    + field + "'");
        }
        const auto* value = std::get_if<std::vector<int64_t>>(&it->second);
        if(value == nullptr)
        {
            throw std::invalid_argument("metadata field '" + field + "' of kernel '"
                                        + toString(kernelId) + "' is not an int list");
        }
        return *value;
    }
};

// KernelDefinition is built positionally, up to fourteen initializers at a time, so its
// field count is pinned here the way KernelSource's is in Descriptors.hpp. The first
// thirteen fields are the hipdnn_plugin_sdk 1.1.0 layout and `launch` is the fourteenth,
// so a builder written against 1.1.0 still compiles with the same meaning. Two implicit
// conversions make the order matter: std::string to std::filesystem::path, and
// std::shared_ptr<const CompiledLaunch> to std::shared_ptr<const void>. A field inserted
// ahead of either would compile and silently rebind every initializer after it. Only the
// count is checked -- two same-typed members swapped past each other still
// brace-initialize.
static_assert(detail::IS_BRACE_INITIALIZABLE_V<KernelDefinition,
                                               DescriptorId,
                                               DescriptorId,
                                               DescriptorId,
                                               KernelSource,
                                               MetadataValues,
                                               int64_t,
                                               std::vector<std::string>,
                                               std::filesystem::path,
                                               std::string,
                                               std::filesystem::path,
                                               std::map<std::string, KernelSource>,
                                               std::shared_ptr<const void>,
                                               KernelPrepareFn,
                                               std::shared_ptr<const CompiledLaunch>>
                  && !detail::IS_BRACE_INITIALIZABLE_V<KernelDefinition,
                                                       DescriptorId,
                                                       DescriptorId,
                                                       DescriptorId,
                                                       KernelSource,
                                                       MetadataValues,
                                                       int64_t,
                                                       std::vector<std::string>,
                                                       std::filesystem::path,
                                                       std::string,
                                                       std::filesystem::path,
                                                       std::map<std::string, KernelSource>,
                                                       std::shared_ptr<const void>,
                                                       KernelPrepareFn,
                                                       std::shared_ptr<const CompiledLaunch>,
                                                       std::string>,
              "KernelDefinition gained or lost a field; append only, then extend this "
              "assertion and every positional construction of it.");

} // namespace hipdnn_plugin_sdk::ingestor

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
