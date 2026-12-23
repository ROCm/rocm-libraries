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

#ifndef RPP_SPECTROGRAM_SPEC_HPP
#define RPP_SPECTROGRAM_SPEC_HPP

#include "dispatch/op_spec.hpp"

namespace rpp {

struct SpectrogramSpec {
    static constexpr auto supported =
        configs(config(src(DTypes{F32}), dst(kSameDType, Layouts{NFT, NTF})));

    // nfft == 0 means windowLength; any other nfft must hold a whole window. power selects
    // magnitude (1) or power (2) spectrum.
    static RppStatus check(const DescView*, Rpp32s nfft, Rpp32s power, Rpp32s windowLength,
                           Rpp32s windowStep) {
        if (windowLength <= 0 || windowStep <= 0) return RPP_ERROR_INVALID_ARGUMENTS;
        if (nfft != 0 && nfft < windowLength) return RPP_ERROR_INVALID_ARGUMENTS;
        if (power != 1 && power != 2) return RPP_ERROR_INVALID_ARGUMENTS;
        return RPP_SUCCESS;
    }
};

}  // namespace rpp

#endif  // RPP_SPECTROGRAM_SPEC_HPP
