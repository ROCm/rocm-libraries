#pragma once

#include "config_table.hpp"
#include "hipconv/conv_params.hpp"

#include <utility>

namespace hipconv::cdna5::direct
{

// Whether the config table holds a kh x kw filter.
constexpr bool has_filter(int kh, int kw)
{
    for(const auto& f : filter_sizes)
        if(f[0] == kh && f[1] == kw)
            return true;
    return false;
}

// The layer the kernel runs for a layer of one row or one column: a layer of height 1 with a
// 1 x kw filter runs as an image of height N, and a layer of width 1 with a kh x 1 filter runs as
// the same image transposed. On an axis of extent 1 all but one row, or column, of a tile lies
// outside the output; the fold fills them with the batch. The folded layer reads the same memory,
// see docs/algorithms/details/direct/cdna5/direct-unit-axis-fold.md.
//
// Returns par unchanged when no fold applies, and its own result for a folded layer.
inline hipconv::ConvParams fold_unit_axis(const hipconv::ConvParams& par)
{
    // A single image has nothing to fold into the unit axis.
    if(par.n == 1)
        return par;

    hipconv::ConvParams out = par;

    // The axis of extent 1 the batch folds into must be passed through: one tap, no padding,
    // unit stride. Then its output extent is 1 as well.
    const bool unit_w =
        par.w == 1 && par.kw == 1 && par.pad_w == 0 && par.stride_w == 1 && par.q == 1;
    const bool unit_h =
        par.h == 1 && par.kh == 1 && par.pad_h == 0 && par.stride_h == 1 && par.p == 1;
    // A transposed layer needs its filter in the config table, which holds no 1x2 or 1x4.
    if(!unit_h && unit_w && has_filter(1, par.kh))
    {
        // [N, H, 1, C] is the same memory as [N, 1, H, C], and the filter [K, kh, 1, C] the same
        // as [K, 1, kh, C]: swap the axes.
        std::swap(out.h, out.w);
        std::swap(out.p, out.q);
        std::swap(out.kh, out.kw);
        std::swap(out.pad_h, out.pad_w);
        std::swap(out.stride_h, out.stride_w);
        std::swap(out.dilation_h, out.dilation_w);
    }
    else if(!unit_h)
        return par;

    // [N, 1, W, C] is the same memory as [1, N, W, C]. The filter has one tap along H, so its
    // dilation along H does not matter.
    out.dilation_h = 1;
    out.h          = par.n;
    out.p          = par.n;
    out.n          = 1;
    return out;
}

} // namespace hipconv::cdna5::direct
