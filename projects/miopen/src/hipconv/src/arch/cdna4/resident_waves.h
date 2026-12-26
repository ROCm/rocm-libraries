#pragma once

#include "bunnies_cdna4.hpp"
#include "conv_kernel.h"
#include "kernel_resources.h"
#include "launch_params.h"
#include "occupancy.h"
#include "persistent_grid.h"

#include <cstdint>

namespace hipconv::cdna4
{

// gfx950's occupancy limits.
//
// docs/kernel-resources.md, "Occupancy", describes the check against the compiler's
// `; Occupancy:` on the 11121 kernels of a gfx950 build. The SGPR total is fitted to those
// kernels.
inline constexpr OccupancyLimits OCCUPANCY{
    .wave_size          = bunnies::arch_cdna4::wave_size,
    .simds_per_cu       = persistent::NUM_SIMD_PER_CU,
    .max_waves_per_simd = 8,
    .vgprs_per_simd     = 512,
    .vgpr_granule       = 8,
    // Any total from 672 to 767 gives the same occupancy for the at most 108 SGPRs a wave holds.
    .sgprs_per_simd  = 704,
    .sgpr_granule    = 16,
    .lds_bytes       = bunnies::arch_cdna4::lds_bytes,
    .lds_granule     = 1280,
    .barriers_per_cu = 16,
};

constexpr std::uint32_t compiled_waves_per_simd(const KernelResources* resources,
                                                std::uint32_t block)
{
    return hipconv::compiled_waves_per_simd(OCCUPANCY, resources, block);
}

constexpr std::uint32_t resident_waves_per_simd(std::uint32_t compiled,
                                                std::uint64_t grid,
                                                std::uint32_t block,
                                                int cu_count)
{
    return hipconv::resident_waves_per_simd(OCCUPANCY, compiled, grid, block, cu_count);
}

// A conv pass of `lp`'s grid, one task per workgroup, of a kernel with `compiled` waves per SIMD;
// the caller adds its work.
inline PassCost conv_pass(const LaunchParams& lp, std::uint32_t compiled, int cu_count)
{
    const std::uint64_t grid = std::uint64_t{lp.grid.x} * lp.grid.y * lp.grid.z;
    return {.kind           = "conv",
            .grid           = static_cast<std::uint32_t>(grid),
            .block          = lp.block_size.x,
            .tasks          = grid,
            .waves_per_simd = resident_waves_per_simd(compiled, grid, lp.block_size.x, cu_count)};
}

// The same for a kernel with `resources`, at the workgroup size of `lp`.
inline PassCost conv_pass(const LaunchParams& lp, const KernelResources* resources, int cu_count)
{
    return conv_pass(lp, compiled_waves_per_simd(resources, lp.block_size.x), cu_count);
}

} // namespace hipconv::cdna4
