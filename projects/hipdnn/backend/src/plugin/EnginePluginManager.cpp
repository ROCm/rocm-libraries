// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "EnginePluginManager.hpp"

#include "EnginePluginResourceManager.hpp"
#include "PlatformUtils.hpp"
#include "cache/CodeIdentity.hpp"
#include "cache/PluginCacheBridge.hpp"
#include "cache/UnifiedCache.hpp"

#include <mutex>
#include <string>

namespace hipdnn_backend::plugin
{

std::shared_ptr<cache::PluginCacheContext>
    EnginePluginManager::createCacheContext(const EnginePlugin& plugin) const
{
    return cache::PluginCacheContext::create(
        plugin.cachedName(), std::string(plugin.version()), plugin.libraryPath(), [] {
            return EnginePluginResourceManager::isShuttingDown()
                   || platform_utilities::isProcessTerminating();
        });
}

EngineRevisions EnginePluginManager::engineRevisions(int64_t engineId) const
{
    const auto* owner = engineOwner(engineId);
    if(owner == nullptr)
    {
        return {};
    }

    // Held while querying the plugin or hashing its library so each live engine (including
    // declining ones) and each plugin library is resolved once.
    const std::lock_guard<std::mutex> lock(_revisionsMutex);
    if(const auto cached = _engineRevisions.find(engineId); cached != _engineRevisions.end())
    {
        return cached->second;
    }

    if(owner->hasEngineRevisions())
    {
        if(auto reported = owner->getEngineRevisions(engineId))
        {
            return _engineRevisions.emplace(engineId, std::move(*reported)).first->second;
        }
    }

    auto memo = _libraryRevisions.find(owner);
    if(memo == _libraryRevisions.end())
    {
        memo = _libraryRevisions.emplace(owner, libraryRevision(*owner)).first;
    }

    EngineRevisions resolved{};
    if(memo->second.has_value())
    {
        // The prefix keeps a library identity from ever equalling a string a plugin reports.
        auto revision = "plugin:" + *memo->second;
        resolved = EngineRevisions{revision, std::move(revision), false};
    }
    return _engineRevisions.emplace(engineId, std::move(resolved)).first->second;
}

std::optional<std::string> EnginePluginManager::libraryRevision(const EnginePlugin& plugin) const
{
    const auto& library = plugin.libraryPath();
    if(library.empty())
    {
        return std::nullopt;
    }
    const auto stamp = _libraryStamps.find(&plugin);
    if(stamp == _libraryStamps.end())
    {
        return std::nullopt;
    }
    try
    {
        return cache::libraryRevisionFallback(
            cache::UnifiedCache::instance(), library, stamp->second);
    }
    catch(const std::exception& e)
    {
        HIPDNN_BACKEND_LOG_WARN("Plugin '{}': its library identity could not be computed: {}. "
                                "Its engines that report no revisions are not cached.",
                                plugin.cachedName(),
                                e.what());
        return std::nullopt;
    }
}

} // namespace hipdnn_backend::plugin
