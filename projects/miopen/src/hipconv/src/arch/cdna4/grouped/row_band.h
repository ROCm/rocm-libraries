#pragma once

#include "mathutil.h"

namespace hipconv::cdna4
{

// The kernels call band_outputs, return on an empty band, then call band_inputs. Computing the
// inputs before the return added spills to six grouped_32c kernels.
struct BandOutputs
{
    int p_lo;
    int p_hi;
};

struct BandInputs
{
    int y_begin;
    int hi_eff;
};

// Row band `band` of the h_split bands a grouped fprop or dgrad kernel splits an output plane
// into, with input rows counted at positions of dY upsampled by ups.
//
// The band computes output rows [p_lo, p_hi), counted at stride 1, from the hi_eff input rows
// starting at y_begin; it is empty when p_lo >= p_hi. y_begin is a multiple of kh, which the
// accumulator ring needs, and of ups, so it is a real row.
struct RowBand
{
    int p_lo;
    int p_hi;
    int y_begin;
    int hi_eff;
};

constexpr int band_plane_rows(int hi, int ups)
{
    return (ups > 1) ? (hi - 1) * ups + 1 : hi;
}

constexpr BandOutputs
band_outputs(int band, int h_split, int hi, int ho, int py, int kh, int stride, int ups)
{
    const int p_total = (stride == 2) ? band_plane_rows(hi, ups) + 2 * py - (kh - 1) : ho;
    const int p_band  = ((p_total + h_split - 1) / h_split + stride - 1) / stride * stride;
    const int p_lo    = band * p_band;
    return {p_lo, minimum(p_total, p_lo + p_band)};
}

constexpr BandInputs band_inputs(BandOutputs out, int hi, int py, int kh, int ups)
{
    const int y_begin = maximum(out.p_lo - py, 0) / (kh * ups) * (kh * ups);
    const int y_end   = minimum(band_plane_rows(hi, ups), out.p_hi - py + kh - 1);
    return {y_begin, (y_end - y_begin - 1) / ups * ups + 1};
}

constexpr RowBand
row_band(int band, int h_split, int hi, int ho, int py, int kh, int stride, int ups)
{
    const BandOutputs out = band_outputs(band, h_split, hi, ho, py, kh, stride, ups);
    const BandInputs in   = band_inputs(out, hi, py, kh, ups);
    return {out.p_lo, out.p_hi, in.y_begin, in.hi_eff};
}

} // namespace hipconv::cdna4
