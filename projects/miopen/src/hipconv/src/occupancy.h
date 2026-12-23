#pragma once

#include "kernel_resources.h"

#include <algorithm>
#include <cstdint>

namespace hipconv
{

// The registers, LDS and wave slots of an architecture, which limit a kernel's occupancy as the
// compiler computes it (AMDGPU::IsaInfo in LLVM). docs/kernel-resources.md, "Occupancy", gives
// each architecture's values and how they were checked.
struct OccupancyLimits
{
    std::uint32_t wave_size;
    std::uint32_t simds_per_cu;
    std::uint32_t max_waves_per_simd;
    // Vector registers per lane of a SIMD, arch and accumulation registers together.
    std::uint32_t vgprs_per_simd;
    std::uint32_t vgpr_granule;
    // Scalar registers of a SIMD that its waves share; 0 where they do not limit occupancy.
    std::uint32_t sgprs_per_simd;
    std::uint32_t sgpr_granule;
    std::uint32_t lds_bytes;
    // LDS is allocated to a workgroup in units of this many bytes.
    std::uint32_t lds_granule;
    // Workgroups of more than one wave each hold a barrier; a CU has this many.
    std::uint32_t barriers_per_cu;
};

// The compiled resources of the kernel whose handle is `handle`, or nullptr for no kernel.
inline const KernelResources* resources_of(const void* handle)
{
    return handle ? find_kernel_resources(handle) : nullptr;
}

// Workgroups of `block` threads, each allocating `lds_bytes` of LDS, that a CU holds at once.
//
// The least of three limits, as LLVM computes them (getMaxWorkGroupsPerCU and
// getOccupancyWithWorkGroupSizes): the CU's wave slots, its barriers when a workgroup has more
// than one wave, and its LDS. 0 if one workgroup does not fit.
constexpr std::uint32_t
workgroups_per_cu(const OccupancyLimits& limits, std::uint32_t block, std::uint32_t lds_bytes)
{
    const std::uint32_t slots    = limits.max_waves_per_simd * limits.simds_per_cu;
    const std::uint32_t wg_waves = (block + limits.wave_size - 1) / limits.wave_size;
    std::uint32_t workgroups =
        wg_waves == 1 ? slots : std::min(slots / wg_waves, limits.barriers_per_cu);
    if(lds_bytes != 0)
    {
        const std::uint32_t allocated =
            (lds_bytes + limits.lds_granule - 1) / limits.lds_granule * limits.lds_granule;
        workgroups = std::min(workgroups, limits.lds_bytes / allocated);
    }
    return workgroups;
}

// The register limit of a kernel's waves per SIMD: the lesser of the vector-register limit and,
// where scalar registers limit occupancy, the scalar-register limit.
constexpr std::uint32_t register_waves_per_simd(const OccupancyLimits& limits,
                                                const KernelResources& resources)
{
    const auto align_up = [](std::uint32_t n, std::uint32_t granule) {
        return (n + granule - 1) / granule * granule;
    };
    std::uint32_t occupancy =
        std::min(limits.vgprs_per_simd /
                     align_up(std::max<std::uint32_t>(resources.vgprs, 1), limits.vgpr_granule),
                 limits.max_waves_per_simd);
    if(limits.sgprs_per_simd != 0)
        occupancy =
            std::min(occupancy,
                     limits.sgprs_per_simd / align_up(std::max<std::uint32_t>(resources.sgprs, 1),
                                                      limits.sgpr_granule));
    return occupancy;
}

// Waves per SIMD of a kernel launched with workgroups of `block` threads, by LLVM's occupancy
// model at that workgroup size.
//
// The lesser of the register limit and the waves of the workgroups a CU holds, spread over its
// SIMDs. `dynamic_lds_bytes`, the launch's dynamic LDS, adds to the kernel's static LDS. The
// compiler's `; Occupancy:` is a different value, the model's best case over every workgroup
// size the kernel's launch bounds allow (docs/kernel-resources.md, "Occupancy").
//
// 0 if the kernel cannot launch with that workgroup, or if `resources` is null, a kernel the
// table does not know.
constexpr std::uint32_t compiled_waves_per_simd(const OccupancyLimits& limits,
                                                const KernelResources* resources,
                                                std::uint32_t block,
                                                std::uint32_t dynamic_lds_bytes = 0)
{
    if(resources == nullptr || block == 0 || block > resources->max_flat_workgroup_size)
        return 0;
    const std::uint32_t simds    = limits.simds_per_cu;
    const std::uint32_t wg_waves = (block + limits.wave_size - 1) / limits.wave_size;
    const std::uint32_t workgroups =
        workgroups_per_cu(limits, block, resources->lds_bytes + dynamic_lds_bytes);
    return std::min(register_waves_per_simd(limits, *resources),
                    (workgroups * wg_waves + simds - 1) / simds);
}

// Waves resident on each SIMD of a CU: the lesser of the workgroups per CU that the compiled
// occupancy admits and the ceil(grid / cu_count) of the launch, in waves per SIMD.
//
// 0 where `compiled` is 0, the kernel being unknown.
constexpr std::uint32_t resident_waves_per_simd(const OccupancyLimits& limits,
                                                std::uint32_t compiled,
                                                std::uint64_t grid,
                                                std::uint32_t block,
                                                int cu_count)
{
    if(compiled == 0 || grid == 0 || block == 0 || cu_count <= 0)
        return 0;
    const std::uint64_t simds    = limits.simds_per_cu;
    const std::uint64_t wg_waves = (block + limits.wave_size - 1) / limits.wave_size;
    const std::uint64_t fit      = std::max<std::uint64_t>(1, compiled * simds / wg_waves);
    const std::uint64_t launched = (grid + cu_count - 1) / cu_count;
    return static_cast<std::uint32_t>((std::min(fit, launched) * wg_waves + simds - 1) / simds);
}

} // namespace hipconv
