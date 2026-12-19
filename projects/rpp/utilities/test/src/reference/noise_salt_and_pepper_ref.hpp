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

#ifndef RPP_TEST_NOISE_SALT_AND_PEPPER_REF_H
#define RPP_TEST_NOISE_SALT_AND_PEPPER_REF_H

#include <rpp/rpp.h>

#include <cstddef>

#include "framework/config_param.hpp"
#include "framework/intensity.hpp"
#include "framework/tensor_setup.hpp"

namespace rpptest {

/*
Reference model: salt_and_pepper_noise   (deterministic corners only)

RPP op
  rppt_salt_and_pepper_noise   (Image / Effects augmentation)

Description
  Each destination pixel is, with probability noiseProbability, a noise
  pixel; otherwise it equals the source. A noise pixel is salt with
  probability saltProbability and pepper otherwise, and every channel of it
  takes that value. salt and pepper are given in [0,1] intensity.

Expression
  dst(x, y, c) = src(x, y, c)   unchanged pixel
               = salt           noise pixel, salt
               = pepper         noise pixel, pepper

Per-type form
  salt and pepper are mapped to stored units with from_unit: U8 round(v*255),
  I8 round(v*255) - 128, F32/F16 v.

Scope
  Which pixels are noise is random, so only the corners where it is not are
  modelled: noiseProbability = 0 (identity, see the test's Identity check)
  and noiseProbability = 1 with saltProbability 0 or 1 (every pixel pepper or
  salt). The rest is covered by invariants and rate bounds in the test file.
*/
template <typename T>
void salt_and_pepper_fill_reference(const RpptDesc& dd, T* dst, DType dt, const RpptROI* roi,
                                    RpptRoiType roiType, double value) {
    const T stored = from_double<T>(from_unit(value, dt));
    for_each_roi_io(dd, roi, roiType,
                    [&](Rpp32u, Rpp32u, Rpp32u, Rpp32u, std::size_t, std::size_t dstIdx) {
                        dst[dstIdx] = stored;
                    });
}

}  // namespace rpptest

#endif  // RPP_TEST_NOISE_SALT_AND_PEPPER_REF_H
