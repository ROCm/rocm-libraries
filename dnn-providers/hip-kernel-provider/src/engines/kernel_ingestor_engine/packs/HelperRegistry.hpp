// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

/// @file HelperRegistry.hpp
/// The registry the conv AOT packs file their non-matched kernels in: the dgrad helpers
/// and table upload (ConvDgradAotNative.cpp), the gfx942 wgrad helpers
/// (Gfx942ConvWgradNative.cpp), the gfx950 wgrad fold and reduce helpers
/// (ConvWgradAotNative.cpp) and the NCHW transposes
/// (ConvNchwTranspose.hpp). No native hook sees the catalog, so an engine's
/// KernelPrepareFn files each such kernel when the engine's shared state is built, which
/// precedes any match and any dispatch, and the matcher and the dispatch look it up here.
namespace hip_kernel_provider::kernel_ingestor_engine
{

/// Kernels filed by @p Key (ordered by operator<). A key holding two different live kernels
/// is ambiguous and serves nothing; filing the same kernel again replaces it.
///
/// A kernel filed with an @p owner, the payload the prepare hook returned for it, which the
/// shared state that loaded the kernel holds, lives as long as that owner: a state built
/// again (the engine loaded anew, possibly from a rebuilt catalog whose helpers have other
/// kernel ids) files its kernels afresh, and the entries of a released state stop counting
/// instead of leaving every key ambiguous. The module-cache resets leave the registry
/// alone: they keep the shared states, whose matchers still need their kernels. A kernel
/// filed without an owner lives as long as the registry.
template <typename Key>
class HelperRegistry
{
public:
    using KernelDefinition = hipdnn_plugin_sdk::ingestor::KernelDefinition;

    void add(Key key, const KernelDefinition& kernel)
    {
        file(std::move(key), kernel, {}, false);
    }

    void add(Key key, const KernelDefinition& kernel, const std::shared_ptr<const void>& owner)
    {
        file(std::move(key), kernel, owner, true);
    }

    /// The kernel filed under @p key, when exactly one live one is.
    std::optional<KernelDefinition> find(const Key& key) const
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        const auto it = _kernels.find(key);
        if(it == _kernels.end())
        {
            return std::nullopt;
        }
        const auto* found = single(it->second);
        return found == nullptr ? std::nullopt : std::optional<KernelDefinition>(*found);
    }

    /// Every key @p accept admits that holds exactly one live kernel, in key order.
    template <typename Accept>
    std::vector<Key> keys(const Accept& accept) const
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        std::vector<Key> found;
        for(const auto& [key, entries] : _kernels)
        {
            if(single(entries) != nullptr && accept(key))
            {
                found.push_back(key);
            }
        }
        return found;
    }

private:
    struct Entry
    {
        KernelDefinition kernel;
        std::weak_ptr<const void> owner;
        bool owned;

        bool live() const
        {
            return !owned || !owner.expired();
        }
    };

    void file(Key key,
              const KernelDefinition& kernel,
              const std::shared_ptr<const void>& owner,
              bool owned)
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        auto& entries = _kernels[std::move(key)];
        entries.erase(std::remove_if(entries.begin(),
                                     entries.end(),
                                     [](const Entry& entry) { return !entry.live(); }),
                      entries.end());
        for(auto& entry : entries)
        {
            if(entry.kernel.kernelId == kernel.kernelId)
            {
                entry = Entry{stripped(kernel), owner, owned};
                return;
            }
        }
        entries.push_back(Entry{stripped(kernel), owner, owned});
    }

    /// The one live kernel of @p entries, else nullptr.
    static const KernelDefinition* single(const std::vector<Entry>& entries)
    {
        const KernelDefinition* found = nullptr;
        for(const auto& entry : entries)
        {
            if(!entry.live())
            {
                continue;
            }
            if(found != nullptr)
            {
                return nullptr;
            }
            found = &entry.kernel;
        }
        return found;
    }

    /// The kernel without the engine's prepared state, which the registry must not keep.
    static KernelDefinition stripped(const KernelDefinition& kernel)
    {
        auto copy = kernel;
        copy.prepared = nullptr;
        copy.preparedBy = nullptr;
        return copy;
    }

    mutable std::mutex _mutex;
    std::map<Key, std::vector<Entry>> _kernels;
};

} // namespace hip_kernel_provider::kernel_ingestor_engine
