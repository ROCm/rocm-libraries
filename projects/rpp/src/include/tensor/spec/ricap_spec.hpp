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

#ifndef RPP_RICAP_SPEC_HPP
#define RPP_RICAP_SPEC_HPP

#include "dispatch/op_spec.hpp"
#include "rppt_validate.hpp"

namespace rpp {

struct RicapSpec {
    static constexpr auto supported =
        configs(config(src(DTypes{U8, F16, F32, I8}, Layouts{NCHW, NHWC}, Channels{1, 3}),
                       dst(kSameDType, Layouts{NCHW, NHWC}, kSameChannels)));
    // Needs a batch of at least 2, permutation entries naming images of the batch and four
    // in-bounds crop regions.
    static RppStatus check(const DescView* d, RpptDescPtr srcDescPtr, const Rpp32u* permutation,
                           RpptROIPtr cropRegions, RpptRoiType roiType) {
        if (d[0].n == 1) return RPP_ERROR;
        if (!cropRegions) return RPP_ERROR_INVALID_ARGUMENTS;
        for (Rpp32u i = 0; i < 4 * d[0].n; i++)
            if (permutation[i] >= d[0].n) return RPP_ERROR_INVALID_ARGUMENTS;
        for (int i = 0; i < 4; i++)
            if (check_roi_out_of_bounds(&cropRegions[i], srcDescPtr, roiType) == -1)
                return RPP_ERROR_OUT_OF_BOUND_SRC_ROI;
        return RPP_SUCCESS;
    }
};

}  // namespace rpp

#endif  // RPP_RICAP_SPEC_HPP
