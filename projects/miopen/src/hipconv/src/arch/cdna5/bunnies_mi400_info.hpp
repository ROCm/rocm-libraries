#pragma once

#include <cstddef>

namespace bunnies
{

// Fixed MI400 hardware parameters. Kept apart from arch_mi400 so that host-only code, such as the
// kernel configurations and their selectors, can use them without the device intrinsics.
struct mi400_info
{
    static constexpr int wave_size           = 32;
    static constexpr int simds_per_wgp       = 4; // A workgroup's waves go round robin over them.
    static constexpr int dword_size          = 4; // Bytes of a VGPR lane and of an LDS bank word.
    static constexpr int vgprs_per_simd_lane = 1024;
    // A wave32 wave's VGPRs are allocated in blocks of 16: COMPUTE_PGM_RSRC1.VGPRS counts blocks
    // of 16 up to 1024 in the MI400 register spec, and LLVM's getVGPRAllocGranule returns 16 for
    // gfx1250 wave32 (GFX10.3+ instructions).
    static constexpr int vgpr_alloc_granule = 16;
    static constexpr std::size_t lds_bytes  = 320 * 1024;
    // A workgroup's LDS is allocated in blocks of 2048 bytes: LLVM's FeatureISAVersion12_50 has
    // FeatureLDSAllocGranularity2048.
    static constexpr int lds_alloc_granule = 2048;
};

} // namespace bunnies
