#pragma once

#include <cstddef>
#include <cstdint>

namespace bunnies
{

// Fixed CDNA 4 hardware parameters. Kept apart from arch_cdna4 so that host-only code, such as the
// kernel configurations and their selectors, can use them without the device intrinsics.
struct cdna4_info
{
    static constexpr int wave_size         = 64;
    static constexpr std::size_t lds_bytes = 160 * 1024;
    // The largest counts an s_waitcnt encodes.
    static constexpr uint16_t max_vmcnt   = 63;
    static constexpr uint16_t max_lgkmcnt = 15;
    static constexpr uint16_t max_expcnt  = 7;
};

} // namespace bunnies
