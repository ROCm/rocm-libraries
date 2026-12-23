// gfx1250's wave size and dense 16-bit matrix rate (ArchRates in src/arch_registry.h).

#include "arch_registry.h"
#include "bunnies_mi400_info.hpp"
#include "wmma_flops.h"

extern const hipconv::ArchRates rates_cdna5{
    .wave_size = bunnies::mi400_info::wave_size,
    .dense_16bit_cycles_per_flop =
        hipconv::cdna5::WMMA_16X16X32.cycles / hipconv::cdna5::WMMA_16X16X32.flops,
};
