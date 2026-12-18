// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "Handle.hpp"
#include <atomic>
#include <hipdnn_plugin_sdk/DeviceQuery.hpp>
#include <spdlog/fmt/fmt.h>
#include <utility>

using namespace hipdnn_backend::plugin;

namespace
{
std::atomic<size_t>& activeHandleCount() noexcept
{
    static std::atomic<size_t> s_count{0};
    return s_count;
}
} // namespace

hipdnnHandle::ActiveHandleReservation::ActiveHandleReservation()
    : _engaged(true)
{
    const std::lock_guard<std::mutex> lock(hipdnnHandle::lifecycleMutex());
    activeHandleCount().fetch_add(1, std::memory_order_acq_rel);
}

hipdnnHandle::ActiveHandleReservation::~ActiveHandleReservation()
{
    release();
}

hipdnnHandle::ActiveHandleReservation::ActiveHandleReservation(
    ActiveHandleReservation&& other) noexcept
    : _engaged(std::exchange(other._engaged, false))
{
}

hipdnnHandle::ActiveHandleReservation&
    hipdnnHandle::ActiveHandleReservation::operator=(ActiveHandleReservation&& other) noexcept
{
    if(this != &other)
    {
        release();
        _engaged = std::exchange(other._engaged, false);
    }
    return *this;
}

bool hipdnnHandle::ActiveHandleReservation::isEngaged() const noexcept
{
    return _engaged;
}

void hipdnnHandle::ActiveHandleReservation::release() noexcept
{
    if(_engaged)
    {
        _engaged = false;
        const std::lock_guard<std::mutex> lock(hipdnnHandle::lifecycleMutex());
        activeHandleCount().fetch_sub(1, std::memory_order_acq_rel);
    }
}

hipdnnHandle::hipdnnHandle()
    : _pluginResourceManager(EnginePluginResourceManager::create())
    , _heuristicPluginResourceManager(HeuristicPluginResourceManager::create())
{
}

hipdnnHandle::~hipdnnHandle()
{
    _heuristicPluginResourceManager.reset();
    _pluginResourceManager.reset();
    if(_countedAsActive)
    {
        const std::lock_guard<std::mutex> lock(lifecycleMutex());
        activeHandleCount().fetch_sub(1, std::memory_order_acq_rel);
    }
}

std::mutex& hipdnnHandle::lifecycleMutex()
{
    static auto* s_mutex = new std::mutex();
    return *s_mutex;
}

bool hipdnnHandle::hasActiveHandles() noexcept
{
    return activeHandleCount().load(std::memory_order_acquire) > 0;
}

void hipdnnHandle::adoptActiveReservation(ActiveHandleReservation&& reservation) noexcept
{
    if(!reservation._engaged)
    {
        return;
    }
    if(_countedAsActive)
    {
        reservation.release();
        return;
    }
    reservation._engaged = false;
    _countedAsActive = true;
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
