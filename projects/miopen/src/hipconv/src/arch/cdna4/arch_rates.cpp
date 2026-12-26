// gfx950's wave size and dense 16-bit matrix rate (ArchRates in src/arch_registry.h).

#include "arch_registry.h"
#include "mfma_flops.h"

extern const hipconv::ArchRates rates_cdna4{
    .wave_size = 64,
    .dense_16bit_cycles_per_flop =
        hipconv::cdna4::MFMA_16X16X32.cycles / hipconv::cdna4::MFMA_16X16X32.flops,
};

// gfx942 and the other untabulated architectures must keep gfx950's rate.
static_assert(hipconv::UNTABULATED_DENSE_16BIT_CYCLES_PER_FLOP ==
              hipconv::cdna4::MFMA_16X16X32.cycles / hipconv::cdna4::MFMA_16X16X32.flops);
