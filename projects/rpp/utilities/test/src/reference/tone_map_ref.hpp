/*
MIT License

Copyright (c) 2026 Advanced Micro Devices, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#ifndef RPP_TEST_TONE_MAP_REF_H
#define RPP_TEST_TONE_MAP_REF_H

#include <rpp/rpp.h>

#include <cmath>
#include <cstddef>

#include "framework/config_param.hpp"
#include "framework/intensity.hpp"
#include "framework/tensor_setup.hpp"

namespace rpptest {

/*
Reference model: tone_map

RPP op
  rppt_tone_map   (Image / Color augmentation)

Description
  Reinhard global tone mapping. Each pixel's Rec.709 luminance L is
  compressed to L / (1 + L) and the colour channels are scaled by the same
  factor, so hue is kept while bright pixels are pulled down. A gamma > 0
  then encodes the result with the power 1 / gamma; gamma = 1 is a no-op.
  For a 1-channel image the pixel value is its own luminance.

Expression
  In normalized [0,1] intensity:

  L            = 0.2126 R + 0.7152 G + 0.0722 B     (3 channels)
  L            = v                                  (1 channel)
  dst(x, y, c) = ( src(x, y, c) / (1 + L) )^(1 / gamma)

Per-type form
  Applied in normalized [0,1] space (to_unit -> map -> from_unit). Integer
  types round to nearest; I8 is the same intensity shifted -128.
*/
inline double tone_map_channel(double unit, double luminance, double gamma) {
    return std::pow(unit / (1.0 + luminance), 1.0 / gamma);
}

template <typename T>
void tone_map_reference(const T* src, const RpptDesc& sd, T* dst, const RpptDesc& dd, DType dt,
                        const RpptROI* roi, RpptRoiType roiType, double gamma) {
    for_each_roi_pixel(
        sd, dd, roi, roiType, [&](Rpp32u, Rpp32u, Rpp32u, std::size_t srcPix, std::size_t dstPix) {
            double unit[3] = {};
            for (Rpp32u c = 0; c < sd.c; ++c)
                unit[c] = to_unit(to_double(src[channel_index(sd, srcPix, c)]), dt);
            const double luminance =
                sd.c == 3 ? 0.2126 * unit[0] + 0.7152 * unit[1] + 0.0722 * unit[2] : unit[0];
            for (Rpp32u c = 0; c < sd.c; ++c)
                dst[channel_index(dd, dstPix, c)] =
                    from_double<T>(from_unit(tone_map_channel(unit[c], luminance, gamma), dt));
        });
}

}  // namespace rpptest

#endif  // RPP_TEST_TONE_MAP_REF_H
