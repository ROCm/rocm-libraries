#pragma once

// The compiled configs of the Cook-Toom kernel on CDNA 5. Free of device code so that the
// autoshard generator can read `num_configs`; the kernel is in kernel.hpp.

#include "hipconv/conv_params.hpp"

#include <array>

namespace hipconv::cdna5::cook_toom_f43
{

using namespace hipconv;

// bufs is the multiply workgroups' LDS buffer count, B in
// docs/algorithms/details/fast/cook-toom-1d-cdna5-layout.md, "LDS of a multiply workgroup". nest
// selects the nested scheme (fast/cook_toom_f43_nested.h) for Kw(5) to Kw(8), in place of the
// filter pieces.
struct Config
{
    int bufs = 3;
    int nest = 0;
};

constexpr auto configs = std::array{Config{3, 0}, Config{3, 1}};

constexpr int num_configs = static_cast<int>(configs.size());

} // namespace hipconv::cdna5::cook_toom_f43
