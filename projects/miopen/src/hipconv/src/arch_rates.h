#pragma once

// The hardware rates of a device's architecture, which the arch registry carries.
//
// Each architecture states its rates in its own directory (ArchRates in arch_registry.h), so
// nothing here selects a rate by gfx name and an unannounced GPU needs no mention in this file.

#include "arch_registry.h"
#include "hipconv/device.hpp"

namespace hipconv
{

// Whether `dev` is a gfx1250, the gfx1250-strict target included.
inline bool is_gfx1250(const Device& dev)
{
    return dev.arch != nullptr && dev.arch->name.starts_with("gfx1250");
}

// The rates of `dev`'s architecture, or the untabulated rates where it has none, as a Device
// planned without an architecture does.
inline ArchRates arch_rates(const Device& dev)
{
    if(dev.arch == nullptr)
        return {.wave_size                   = 64,
                .dense_16bit_cycles_per_flop = UNTABULATED_DENSE_16BIT_CYCLES_PER_FLOP};
    return *dev.arch->rates;
}

inline int wave_size(const Device& dev)
{
    return arch_rates(dev).wave_size;
}

// SIMD cycles per FLOP of the architecture's dense 16-bit matrix instruction, the one rate its
// shapes share: gfx950's 16×16×32 and 32×32×16 MFMAs alike, and gfx1250's 16×16×32 WMMA.
inline double dense_16bit_cycles_per_flop(const Device& dev)
{
    return arch_rates(dev).dense_16bit_cycles_per_flop;
}

} // namespace hipconv
