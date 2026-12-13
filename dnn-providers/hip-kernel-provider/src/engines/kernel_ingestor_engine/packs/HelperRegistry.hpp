// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <map>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

/// @file HelperRegistry.hpp
/// The registry the conv AOT packs file their non-matched kernels in: the dgrad helpers
/// and table upload (ConvDgradAotNative.cpp), the wgrad fold and reduce helpers
/// (ConvWgradAotNative.cpp) and the NCHW transposes (ConvNchwTranspose.hpp). No native
/// hook sees the catalog, so an engine's KernelPrepareFn files each such kernel when the
/// engine's shared state is built, which precedes any match and any dispatch, and the
/// matcher and the dispatch look it up here.
namespace hip_kernel_provider::kernel_ingestor_engine
{

/// Kernels filed by @p Key (ordered by operator<). A key holding two different kernels is
/// ambiguous and serves nothing; filing the same kernel again replaces it.
template <typename Key>
class HelperRegistry
{
public:
    using KernelDefinition = hipdnn_plugin_sdk::ingestor::KernelDefinition;

    void add(Key key, const KernelDefinition& kernel)
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        auto& entries = _kernels[std::move(key)];
        for(auto& entry : entries)
        {
            if(entry.kernelId == kernel.kernelId)
            {
                entry = stripped(kernel);
                return;
            }
        }
        entries.push_back(stripped(kernel));
    }

    /// The kernel filed under @p key, when exactly one is.
    std::optional<KernelDefinition> find(const Key& key) const
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        const auto it = _kernels.find(key);
        if(it == _kernels.end() || it->second.size() != 1)
        {
            return std::nullopt;
        }
        return it->second.front();
    }

    /// Every key @p accept admits that holds exactly one kernel, in key order.
    template <typename Accept>
    std::vector<Key> keys(const Accept& accept) const
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        std::vector<Key> found;
        for(const auto& [key, entries] : _kernels)
        {
            if(entries.size() == 1 && accept(key))
            {
                found.push_back(key);
            }
        }
        return found;
    }

private:
    /// The kernel without the engine's prepared state, which the registry must not keep.
    static KernelDefinition stripped(const KernelDefinition& kernel)
    {
        auto copy = kernel;
        copy.prepared = nullptr;
        copy.preparedBy = nullptr;
        return copy;
    }

    mutable std::mutex _mutex;
    std::map<Key, std::vector<KernelDefinition>> _kernels;
};

} // namespace hip_kernel_provider::kernel_ingestor_engine
