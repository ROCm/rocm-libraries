#pragma once

// Per-architecture dispatch table, keyed by gfx name.
//
// Defined by the generated arch_registry_gen.cpp, whose extern references to
// each arch's ConvAlgorithms force the linker to pull the arch objects out of
// the static library (no --whole-archive needed).

#include "algorithm.h"         // ConvAlgorithm
#include "hipconv/hipconv.hpp" // hipconv::Algorithm
#include "internal_api.h"

#include <cstddef>
#include <span>
#include <string_view>

namespace hipconv
{

// One algorithm offered by an architecture. impl is never null.
struct ArchAlgorithm
{
    Algorithm algorithm;
    const ConvAlgorithm* impl;
};

// The hardware rates a cost model takes from an architecture.
//
// Each architecture's rates are set in the arch_rates.cpp of its directory
// (docs/multi-arch-convergence.md, "An architecture states its own hardware rates").
struct ArchRates
{
    // Lanes of one wave.
    int wave_size;
    // SIMD cycles per FLOP of the architecture's dense 16-bit matrix instruction.
    double dense_16bit_cycles_per_flop;
};

// Dense 16-bit matrix rate of an architecture whose instruction timings are not tabulated:
// gfx950's MFMA 16×16×32, which hipconv applied to every architecture but gfx1250 before each
// stated its own rates. An architecture replaces it in its arch_rates.cpp once its timings are
// measured.
inline constexpr double UNTABULATED_DENSE_16BIT_CYCLES_PER_FLOP = 16.0 / (2.0 * 16 * 16 * 32);

// One architecture: its gfx name, its algorithms in preference order, and its hardware rates.
// `rates` is a pointer, never null, so that the registry stays constant-initialized; a copy of
// `ArchRates` would need the dynamic initialization of the `extern const` rates.
struct ArchEntry
{
    std::string_view name;
    std::span<const ArchAlgorithm> algorithms;
    const ArchRates* rates;
};

} // namespace hipconv

// Global-scope symbols (unmangled by namespace) so the generated TU's extern
// references keep pulling the arch objects out of the static library.
extern HIPCONV_INTERNAL_API const hipconv::ArchEntry hipconv_arch_registry[];
extern HIPCONV_INTERNAL_API const std::size_t hipconv_arch_registry_size;
