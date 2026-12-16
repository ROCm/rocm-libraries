// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace hipdnn_plugin_sdk::heuristics
{

namespace detail
{

template <typename T, typename = void>
struct HasXcdCount : std::false_type
{
};

template <typename T>
struct HasXcdCount<T, std::void_t<decltype(std::declval<const T&>().xcdCount)>> : std::true_type
{
};

template <typename T, typename = void>
struct HasPhysicalMultiProcessorCount : std::false_type
{
};

template <typename T>
struct HasPhysicalMultiProcessorCount<
    T,
    std::void_t<decltype(std::declval<const T&>().physicalMultiProcessorCount)>> : std::true_type
{
};

template <typename T, typename = void>
struct HasComposedProperties : std::false_type
{
};

template <typename T>
struct HasComposedProperties<T, std::void_t<decltype(std::declval<const T&>().properties)>>
    : std::true_type
{
};

template <typename TProperties>
inline const auto& basePropertiesOf(const TProperties& properties) noexcept
{
    if constexpr(HasComposedProperties<TProperties>::value)
    {
        return properties.properties;
    }
    else
    {
        return properties;
    }
}

template <typename TProperties>
inline int64_t xcdCountOf(const TProperties& properties) noexcept
{
    if constexpr(HasXcdCount<TProperties>::value)
    {
        return static_cast<int64_t>(properties.xcdCount);
    }
    else
    {
        return 0;
    }
}

template <typename TProperties>
inline int64_t physicalMultiProcessorCountOf(const TProperties& properties) noexcept
{
    if constexpr(HasPhysicalMultiProcessorCount<TProperties>::value)
    {
        return static_cast<int64_t>(properties.physicalMultiProcessorCount);
    }
    else
    {
        return 0;
    }
}

} // namespace detail

/// @brief The common device vocabulary for HIP and descriptor device properties.
///
/// Accepts `ingestor::DeviceProperties`, composed `PredictionDevice`-like structs (carrying a
/// `.properties` member plus supplemental `xcdCount`/`physicalMultiProcessorCount`), and plain
/// `hipDeviceProp_t`-like structs (which fall back to `0` for `xcd_count` and
/// `physical_cu_count`).
template <typename TProperties>
inline std::vector<std::pair<std::string, std::variant<int64_t, double>>>
    deviceFeatureValues(const TProperties& properties)
{
    const auto& base = detail::basePropertiesOf(properties);
    const auto integral
        = [](auto value) { return std::variant<int64_t, double>{static_cast<int64_t>(value)}; };
    const double bandwidth = base.memoryClockRate > 0 && base.memoryBusWidth > 0
                                 ? 2.0 * static_cast<double>(base.memoryClockRate) * 1000.0
                                       * (static_cast<double>(base.memoryBusWidth) / 8.0)
                                 : 0.0;
    return {{"cu_count", integral(base.multiProcessorCount)},
            {"multi_processor_count", integral(base.multiProcessorCount)},
            {"warp_size", integral(base.warpSize)},
            {"total_global_mem", integral(base.totalGlobalMem)},
            {"memory_bus_width", integral(base.memoryBusWidth)},
            {"memory_clock_rate", integral(base.memoryClockRate)},
            {"lds_size", integral(base.sharedMemPerBlock)},
            {"peak_memory_bandwidth", bandwidth},
            {"clock_rate", integral(base.clockRate)},
            {"l2_cache_size", integral(base.l2CacheSize)},
            {"regs_per_block", integral(base.regsPerBlock)},
            {"xcd_count", integral(detail::xcdCountOf(properties))},
            {"physical_cu_count", integral(detail::physicalMultiProcessorCountOf(properties))}};
}

} // namespace hipdnn_plugin_sdk::heuristics
