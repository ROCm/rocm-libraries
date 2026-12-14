// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "Handle.hpp"
#include <hipdnn_plugin_sdk/DeviceQuery.hpp>
#include <spdlog/fmt/fmt.h>

using namespace hipdnn_backend::plugin;

namespace
{
size_t& activeHandleCount() noexcept
{
    static size_t s_count = 0;
    return s_count;
}
} // namespace

hipdnnHandle::hipdnnHandle()
    : _pluginResourceManager(EnginePluginResourceManager::create())
    , _heuristicPluginResourceManager(HeuristicPluginResourceManager::create())
{
}

hipdnnHandle::~hipdnnHandle()
{
    if(_countedAsActive)
    {
        const std::lock_guard<std::mutex> lock(lifecycleMutex());
        --activeHandleCount();
    }
}

std::mutex& hipdnnHandle::lifecycleMutex()
{
    static auto* s_mutex = new std::mutex();
    return *s_mutex;
}

bool hipdnnHandle::hasActiveHandles() noexcept
{
    return activeHandleCount() > 0;
}

void hipdnnHandle::markCountedAsActive() noexcept
{
    if(!_countedAsActive)
    {
        _countedAsActive = true;
        ++activeHandleCount();
    }
}

void hipdnnHandle::setStream(hipStream_t stream)
{
    _stream = stream;
    _pluginResourceManager->setStream(stream);
}

hipStream_t hipdnnHandle::getStream() const
{
    return _stream;
}

hipError_t hipdnnHandle::getDevice(int* deviceId) const
{
    return hipdnn_plugin_sdk::getDeviceFromStream(getStream(), deviceId);
}

std::shared_ptr<EnginePluginResourceManager> hipdnnHandle::getPluginResourceManager() const
{
    return _pluginResourceManager;
}

std::shared_ptr<HeuristicPluginResourceManager>
    hipdnnHandle::getHeuristicPluginResourceManager() const
{
    return _heuristicPluginResourceManager;
}

size_t hipdnnHandle::getEngineCount() const
{
    return _pluginResourceManager->getEngineCount();
}

std::vector<EngineInfo> hipdnnHandle::getEngineInfos() const
{
    return _pluginResourceManager->getEngineInfos();
}

std::optional<int64_t> hipdnnHandle::findEngineIdByName(std::string_view engineName) const
{
    return _pluginResourceManager->findEngineIdByName(engineName);
}

std::optional<std::string> hipdnnHandle::findEngineNameById(int64_t engineId) const
{
    return _pluginResourceManager->findEngineNameById(engineId);
}

std::string hipdnnHandle::toString() const
{
    std::string str = "hipdnnHandle: {";
    str += "stream="
           + (_stream != nullptr ? fmt::format("{:p}", static_cast<void*>(_stream)) : "null");
    str += ", "
           + (_pluginResourceManager != nullptr ? _pluginResourceManager->toString()
                                                : "pluginResourceManager=null");
    str += '}';
    return str;
}
