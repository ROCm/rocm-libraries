#pragma once

#include "bunnies_mi400_info.hpp"
#include "conv_kernel.h"
#include "kernel_resources.h"
#include "launch_params.h"
#include "occupancy.h"

#include <cstddef>
#include <cstdint>

namespace hipconv::cdna5
{

// gfx1250's occupancy limits.
//
// The values are LLVM's for gfx1250; docs/kernel-resources.md, "Occupancy", cites them and
// describes the check against the compiler's `; Occupancy:`. Scalar registers do not limit
// occupancy. gfx1250 has no WGP mode, so the barrier count is that of CU mode.
inline constexpr OccupancyLimits OCCUPANCY{
    .wave_size          = bunnies::mi400_info::wave_size,
    .simds_per_cu       = bunnies::mi400_info::simds_per_wgp,
    .max_waves_per_simd = 16,
    .vgprs_per_simd     = bunnies::mi400_info::vgprs_per_simd_lane,
    .vgpr_granule       = bunnies::mi400_info::vgpr_alloc_granule,
    .sgprs_per_simd     = 0,
    .sgpr_granule       = 1,
    .lds_bytes          = bunnies::mi400_info::lds_bytes,
    .lds_granule        = bunnies::mi400_info::lds_alloc_granule,
    .barriers_per_cu    = 16,
};

// Waves resident on each SIMD when the kernel whose handle is `handle` launches `grid` workgroups
// of `block` threads with `dynamic_lds_bytes` of dynamic LDS each; 0 for a kernel absent from the
// kernel resource table.
inline std::uint32_t resident_waves(const void* handle,
                                    std::uint64_t grid,
                                    std::uint32_t block,
                                    std::size_t dynamic_lds_bytes,
                                    int cu_count)
{
    const std::uint32_t compiled = compiled_waves_per_simd(
        OCCUPANCY, resources_of(handle), block, static_cast<std::uint32_t>(dynamic_lds_bytes));
    return resident_waves_per_simd(OCCUPANCY, compiled, grid, block, cu_count);
}

// A conv pass of `lp`'s grid, one task per workgroup, of the kernel whose handle is `handle`; the
// caller adds the pass's work.
inline PassCost conv_pass(const LaunchParams& lp, const void* handle, int cu_count)
{
    const std::uint64_t grid  = std::uint64_t{lp.grid.x} * lp.grid.y * lp.grid.z;
    const std::uint32_t block = lp.block_size.x * lp.block_size.y * lp.block_size.z;
    return {.kind  = "conv",
            .grid  = static_cast<std::uint32_t>(grid),
            .block = block,
            .tasks = grid,
            .waves_per_simd =
                resident_waves(handle, grid, block, lp.dynamic_shared_bytes, cu_count)};
}

} // namespace hipconv::cdna5
