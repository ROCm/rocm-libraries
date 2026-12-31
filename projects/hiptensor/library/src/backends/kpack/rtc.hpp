/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 *******************************************************************************/

// Run-time compilation of HIP C++ with hipRTC, for the JIT of a backend.
//
// hipRTC brings the HIP device API itself (it pre-includes its runtime header), so the sources
// must not include the HIP headers or the C++ standard library. The headers a source includes are
// given as files (name, contents), written once per process under a private temporary directory
// passed with -I.

#ifndef HIPTENSOR_BACKENDS_KPACK_RTC_HPP
#define HIPTENSOR_BACKENDS_KPACK_RTC_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hiptensor
{
    namespace kpack
    {
        // A header of the sources: its include name (e.g. "device/k.hpp") and contents.
        struct RtcFile
        {
            std::string          name;
            unsigned char const* data = nullptr;
            size_t               size = 0;
        };

        // The linked hipRTC.
        struct RtcInfo
        {
            bool        available = false;
            std::string reason; // why it is not available
            // "hiprtc-<major>.<minor>;hip-<runtime version>": part of every kernel cache entry
            std::string compilerId;
        };

        // Probed once per process.
        RtcInfo const& rtcInfo();

        // Compiles `source` for `isa` (a device's architecture name with its target features)
        // with the headers `files` (kept under the directory of `filesId`, one per process) and
        // `options` after the defaults: the code object, or false with `log` set.
        bool rtcCompile(std::string const&              source,
                        std::string const&              isa,
                        std::vector<RtcFile> const&     files,
                        std::string const&              filesId,
                        std::vector<std::string> const& options,
                        std::vector<uint8_t>&           code,
                        std::string&                    log);
    } // namespace kpack
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KPACK_RTC_HPP
