/*
MIT License

Copyright (c) 2019 - 2026 Advanced Micro Devices, Inc.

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

/**
 * @file normalize_ops.hpp
 * @brief Per-channel scale and shift, shared by the normalizing copy and resize ops.
 */

#ifndef RPP_DRIVER_CORE_NORMALIZE_OPS_HPP
#define RPP_DRIVER_CORE_NORMALIZE_OPS_HPP

#include "driver/core/kernel_math.hpp"
#include "driver/core/pixel_traits.hpp"

namespace rpp {

// crop_mirror_normalize: x * multiplier + offset, per image and channel, with the offset in 0-255
// intensity units, so the result stays in the source's units.
// Held by value so a loop storing through a byte pointer need not reload it.
struct NormalizeValue {
    float scale[3], bias[3];
    template <typename V>
    RPP_HOST_DEVICE V operator()(V x, int c) const {
        return vfma(x, scale[c], bias[c]);
    }
};
template <>
struct StoresUnclamped<NormalizeValue> : std::true_type {};

// The NormalizeValue of image b, for tensors of `channels` entries per image; offsets are scaled
// by offsetScale, the intensity_scale of the source type.
struct NormalizeParams {
    const Rpp32f* multiplier;
    const Rpp32f* offset;
    int channels;
    float offsetScale;
    RPP_HOST_DEVICE NormalizeValue operator()(int b) const {
        NormalizeValue v{};
        for (int c = 0; c < channels; c++) {
            v.scale[c] = multiplier[b * channels + c];
            v.bias[c] = offset[b * channels + c] * offsetScale;
        }
        return v;
    }
};

}  // namespace rpp

#endif  // RPP_DRIVER_CORE_NORMALIZE_OPS_HPP
