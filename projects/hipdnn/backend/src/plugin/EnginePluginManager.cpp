// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "EnginePluginManager.hpp"

#include "EnginePluginResourceManager.hpp"
#include "cache/PluginCacheBridge.hpp"

#include <string>

namespace hipdnn_backend::plugin
{

std::shared_ptr<cache::PluginCacheContext>
    EnginePluginManager::createCacheContext(const EnginePlugin& plugin) const
{
    return cache::PluginCacheContext::create(
        plugin.cachedName(), std::string(plugin.version()), plugin.libraryPath(), [] {
            return EnginePluginResourceManager::isShuttingDown();
        });
}

} // namespace hipdnn_backend::plugin
