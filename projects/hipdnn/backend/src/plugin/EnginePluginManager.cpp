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
    if(const auto reported = _engineRevisions.find(engineId); reported != _engineRevisions.end())
    {
        return reported->second;
    }

    const auto* owner = engineOwner(engineId);
    if(owner == nullptr)
    {
        return {};
    }

    // Held while computing, so concurrent first lookups hash the library once.
    const std::lock_guard<std::mutex> lock(_libraryRevisionsMutex);
    auto memo = _libraryRevisions.find(owner);
    if(memo == _libraryRevisions.end())
    {
        memo = _libraryRevisions.emplace(owner, libraryRevision(*owner)).first;
    }
    if(!memo->second.has_value())
    {
        return {};
    }

    // The prefix keeps a library identity from ever equalling a string a plugin reports.
    auto revision = "plugin:" + *memo->second;
    return EngineRevisions{revision, std::move(revision), false};
}

std::optional<std::string> EnginePluginManager::libraryRevision(const EnginePlugin& plugin) const
{
    const auto& library = plugin.libraryPath();
    if(library.empty())
    {
        return std::nullopt;
    }
    try
    {
        return cache::libraryRevisionFallback(cache::UnifiedCache::instance(), library);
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
