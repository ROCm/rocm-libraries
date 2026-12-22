// gfx942's wave size and dense 16-bit matrix rate (ArchRates in src/arch_registry.h).
//
// gfx942's MFMA timings are not tabulated here, cdna3 declaring no kernels of its own. The
// untabulated rate is the one every architecture but gfx1250 carried before each stated its own,
// so the explicit-GEMM cost on gfx942 is unchanged.

#include "arch_registry.h"

extern const hipconv::ArchRates rates_cdna3{
    .wave_size                   = 64,
    .dense_16bit_cycles_per_flop = hipconv::UNTABULATED_DENSE_16BIT_CYCLES_PER_FLOP,
};
