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

#ifndef RPP_SALT_AND_PEPPER_NOISE_SPEC_HPP
#define RPP_SALT_AND_PEPPER_NOISE_SPEC_HPP

#include "dispatch/op_spec.hpp"

namespace rpp {

struct SaltAndPepperNoiseSpec {
    static constexpr auto supported =
        configs(config(src(DTypes{U8, F16, F32, I8}, Layouts{NCHW, NHWC}, Channels{1, 3}),
                       dst(kSameDType, Layouts{NCHW, NHWC}, kSameChannels)));
    static RppStatus check(const DescView* d, const Rpp32f* noiseProbability,
                           const Rpp32f* saltProbability, const Rpp32f* saltValue,
                           const Rpp32f* pepperValue) {
        auto inUnitRange = [](Rpp32f v) { return v >= 0 && v <= 1; };
        for (Rpp32u i = 0; i < d[0].n; i++)
            if (!inUnitRange(noiseProbability[i]) || !inUnitRange(saltProbability[i]) ||
                !inUnitRange(saltValue[i]) || !inUnitRange(pepperValue[i]))
                return RPP_ERROR_INVALID_ARGUMENTS;
        return RPP_SUCCESS;
    }
};

}  // namespace rpp

#endif  // RPP_SALT_AND_PEPPER_NOISE_SPEC_HPP
