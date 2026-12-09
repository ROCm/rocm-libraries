// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#ifndef __HIPCC_RTC__
#include <atomic>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <hip/hip_runtime.h>

namespace ck_tile {

constexpr unsigned int fnv1a_hash(std::string_view str, unsigned int h = 2166136261u)
{
    return str.empty() ? h
                       : fnv1a_hash(str.substr(1),
                                    (h ^ static_cast<unsigned char>(str.front())) * 16777619u);
}
inline std::string get_device_name()
{
    hipDeviceProp_t props{};
    int device;
    auto status = hipGetDevice(&device);
    if(status != hipSuccess)
    {
        return std::string();
    }
    status = hipGetDeviceProperties(&props, device);
    if(status != hipSuccess)
    {
        return std::string();
    }
    const std::string raw_name(props.gcnArchName);
    const auto name = raw_name.substr(0, raw_name.find(':')); // str.substr(0, npos) returns str.
    switch(fnv1a_hash(name))
    {
    // https://github.com/ROCm/MIOpen/blob/8498875aef84878e04c1eabefdf6571514891086/src/target_properties.cpp#L40
    case fnv1a_hash("Ellesmere"):
    case fnv1a_hash("Baffin"):
    case fnv1a_hash("RacerX"):
    case fnv1a_hash("Polaris10"):
    case fnv1a_hash("Polaris11"):
    case fnv1a_hash("Tonga"):
    case fnv1a_hash("Fiji"):
    case fnv1a_hash("gfx800"):
    case fnv1a_hash("gfx802"):
    case fnv1a_hash("gfx804"): return "gfx803";
    case fnv1a_hash("Vega10"):
    case fnv1a_hash("gfx901"): return "gfx900";
    case fnv1a_hash("10.3.0 Sienna_Cichlid 18"): return "gfx1030";
    default: return name;
    }
}

inline int get_device_revision()
{
    hipDeviceProp_t props{};
    int device;
    auto status = hipGetDevice(&device);
    if(status != hipSuccess)
    {
        return -1; // Error: cannot get device
    }
    status = hipGetDeviceProperties(&props, device);
    if(status != hipSuccess)
    {
        return -1; // Error: cannot get device properties
    }
    return props.asicRevision;
}

inline bool is_gfx11_supported()
{
    return get_device_name() == "gfx1100" || get_device_name() == "gfx1101" ||
           get_device_name() == "gfx1102" || get_device_name() == "gfx1103" ||
           get_device_name() == "gfx1150" || get_device_name() == "gfx1151" ||
           get_device_name() == "gfx1152" || get_device_name() == "gfx1153";
}

inline bool is_gfx117_supported()
{
    return get_device_name() == "gfx1170" || get_device_name() == "gfx1171";
}

inline bool is_gfx120_supported()
{
    return get_device_name() == "gfx1200" || get_device_name() == "gfx1201";
}

inline bool is_gfx95_supported() { return get_device_name() == "gfx950"; }

namespace detail {
inline bool is_gfx125_arch_name(std::string_view arch_name)
{
    return arch_name == "gfx1250" || arch_name == "gfx1251" || arch_name == "gfx1250-strict";
}
} // namespace detail

// "gfx1250-strict" is the same silicon with the non-architected instructions withheld, so every
// gfx125-gated host dispatch applies to it unchanged. It reaches here as a distinct processor
// name rather than a target-id feature: get_device_name() strips a ":xnack+"-style suffix, but
// "-strict" is part of the name itself and survives. The rest of the tree already treats the two
// as one target -- CMakeLists.txt maps both to device id 0x1250, and config.hpp folds
// __gfx1250_strict__ into __gfx125__ -- so an exact compare here is what leaves a strict device
// looking unsupported to the host while its kernels are perfectly loadable.
inline bool is_gfx125_supported()
{
    const std::string name = get_device_name();
    return detail::is_gfx125_arch_name(name);
}

inline bool is_gfx12_supported() { return is_gfx120_supported() || is_gfx125_supported(); }

inline size_t get_num_cus()
{
    hipDeviceProp_t props{};
    int device;
    auto status = hipGetDevice(&device);
    if(status != hipSuccess)
    {
        return 0;
    }
    status = hipGetDeviceProperties(&props, device);
    if(status != hipSuccess)
    {
        return 0;
    }
    return static_cast<size_t>(props.multiProcessorCount);
}

inline size_t get_num_xccs()
{
    int device   = 0;
    int num_xccs = 1;
    auto status  = hipGetDevice(&device);
    if(status != hipSuccess)
    {
        return 0;
    }
    status = hipDeviceGetAttribute(&num_xccs, hipDeviceAttributeNumberOfXccs, device);
    if(status == hipSuccess)
    {
        return num_xccs;
    }
    return 1;
}

namespace detail {
struct DeviceTopology
{
    std::uint32_t num_cus  = 0u;
    std::uint32_t num_xccs = 0u;
    bool is_gfx125         = false;
};

inline constexpr std::uint64_t pack_device_topology(const DeviceTopology& topo)
{
    return (std::uint64_t{1} << 63u) |
           (static_cast<std::uint64_t>(topo.is_gfx125 ? 1u : 0u) << 62u) |
           ((static_cast<std::uint64_t>(topo.num_cus) & 0x1fffffffULL) << 32u) |
           static_cast<std::uint64_t>(topo.num_xccs);
}

inline constexpr DeviceTopology unpack_device_topology(std::uint64_t packed)
{
    return DeviceTopology{static_cast<std::uint32_t>((packed >> 32u) & 0x1fffffffULL),
                          static_cast<std::uint32_t>(packed & 0xffffffffULL),
                          ((packed >> 62u) & 0x1ull) != 0u};
}

inline std::optional<DeviceTopology> get_cached_device_topology()
{
    int dev = 0;
    if(hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64)
        return std::nullopt;
    static std::atomic<std::uint64_t> cache[64]{};
    std::uint64_t packed = cache[dev].load(std::memory_order_relaxed);
    if((packed >> 63u) == 0u)
    {
        int cus = 0;
        if(hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess ||
           cus <= 0)
            return std::nullopt;
        int xccs = 1;
        if(hipDeviceGetAttribute(&xccs, hipDeviceAttributeNumberOfXccs, dev) != hipSuccess ||
           xccs <= 0)
            xccs = 1;
        hipDeviceProp_t props{};
        if(hipGetDeviceProperties(&props, dev) != hipSuccess)
            return std::nullopt;
        const std::string_view raw_name(props.gcnArchName);
        const auto arch_name = raw_name.substr(0, raw_name.find(':'));
        const DeviceTopology topo{static_cast<std::uint32_t>(cus),
                                  static_cast<std::uint32_t>(xccs),
                                  is_gfx125_arch_name(arch_name)};
        packed = pack_device_topology(topo);
        cache[dev].store(packed, std::memory_order_relaxed);
    }
    return unpack_device_topology(packed);
}
} // namespace detail

inline std::pair<std::uint32_t, std::uint32_t> get_num_cus_and_xccs()
{
    if(const auto topo = detail::get_cached_device_topology(); topo.has_value())
        return {topo->num_cus, topo->num_xccs};
    return {static_cast<std::uint32_t>(get_num_cus()), static_cast<std::uint32_t>(get_num_xccs())};
}

namespace detail {
inline std::atomic<std::uint64_t>& fmha_fwd_test_topology_override_slot()
{
    static std::atomic<std::uint64_t> slot{0ull};
    return slot;
}
} // namespace detail

inline void ClearFmhaFwdTestTopologyOverride()
{
    detail::fmha_fwd_test_topology_override_slot().store(0ull, std::memory_order_release);
}

inline bool HasFmhaFwdTestTopologyOverride()
{
    return (detail::fmha_fwd_test_topology_override_slot().load(std::memory_order_acquire) >>
            63u) != 0u;
}

// Bits [0..31]: num_xccs, bits [32..60]: num_cus, bits [61..62]: optional gfx125 arch override
// (00 = query cached device topology / is_gfx125_supported(), 10 = force false, 11 = force true),
// bit 63: active.
inline void SetFmhaFwdTestTopologyOverride(std::uint32_t num_cus,
                                           std::uint32_t num_xccs,
                                           std::optional<bool> gfx125_override = std::nullopt)
{
    if(num_cus == 0u || num_xccs == 0u)
    {
        ClearFmhaFwdTestTopologyOverride();
        return;
    }
    const std::uint64_t arch_bits =
        gfx125_override.has_value() ? (std::uint64_t{2u} | (*gfx125_override ? 1u : 0u)) : 0ull;
    const std::uint64_t packed = (std::uint64_t{1} << 63u) | (arch_bits << 61u) |
                                 ((static_cast<std::uint64_t>(num_cus) & 0x1fffffffULL) << 32u) |
                                 static_cast<std::uint64_t>(num_xccs);
    detail::fmha_fwd_test_topology_override_slot().store(packed, std::memory_order_release);
}

inline std::pair<std::uint32_t, std::uint32_t> GetFmhaFwdCuXccTopology()
{
    const std::uint64_t packed =
        detail::fmha_fwd_test_topology_override_slot().load(std::memory_order_acquire);
    if((packed >> 63u) != 0u)
    {
        return {static_cast<std::uint32_t>((packed >> 32u) & 0x1fffffffULL),
                static_cast<std::uint32_t>(packed & 0xffffffffULL)};
    }
    return get_num_cus_and_xccs();
}

inline bool IsFmhaFwdGfx125Supported()
{
    const std::uint64_t packed =
        detail::fmha_fwd_test_topology_override_slot().load(std::memory_order_acquire);
    if((packed >> 63u) != 0u)
    {
        const std::uint64_t arch_bits = (packed >> 61u) & 0x3ull;
        if((arch_bits & 0x2ull) != 0u)
            return (arch_bits & 0x1ull) != 0u;
    }
    if(const auto topo = detail::get_cached_device_topology(); topo.has_value())
        return topo->is_gfx125;
    return is_gfx125_supported();
}

class ScopedFmhaFwdTestTopologyOverride
{
    public:
    ScopedFmhaFwdTestTopologyOverride(std::uint32_t num_cus,
                                      std::uint32_t num_xccs,
                                      std::optional<bool> gfx125_override = std::nullopt)
        : prev_(detail::fmha_fwd_test_topology_override_slot().load(std::memory_order_acquire))
    {
        SetFmhaFwdTestTopologyOverride(num_cus, num_xccs, gfx125_override);
    }
    ~ScopedFmhaFwdTestTopologyOverride()
    {
        detail::fmha_fwd_test_topology_override_slot().store(prev_, std::memory_order_release);
    }
    ScopedFmhaFwdTestTopologyOverride(const ScopedFmhaFwdTestTopologyOverride&)            = delete;
    ScopedFmhaFwdTestTopologyOverride& operator=(const ScopedFmhaFwdTestTopologyOverride&) = delete;

    private:
    std::uint64_t prev_;
};

} // namespace ck_tile

#endif
