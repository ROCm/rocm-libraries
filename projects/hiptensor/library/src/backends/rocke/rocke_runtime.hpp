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

// The runtime of the rocKE backend: the kernel pack runtime of kpack/runtime.hpp (pack reader, code
// object loader, launch programs), and where rocKE's packs are (rocke.htpk, see
// cmake/Functions/hiptensorRockePack.cmake).

#ifndef HIPTENSOR_BACKENDS_ROCKE_ROCKE_RUNTIME_HPP
#define HIPTENSOR_BACKENDS_ROCKE_ROCKE_RUNTIME_HPP

#include <string>

#include "../kpack/runtime.hpp"

namespace hiptensor
{
    namespace rockebackend
    {
        using kpack::ArgWriter;
        using kpack::BufferRole;
        using kpack::KernelArg;
        using kpack::LaunchStep;
        using kpack::magicU31;
        using kpack::MemsetStep;
        using kpack::Pack;
        using kpack::PackKernel;
        using kpack::Program;
        using kpack::runProgram;
        using kpack::ScalarRole;
        using kpack::sha256;

        // The rocKE pack of a GPU target (base name, e.g. "gfx950"), mapped once per process.
        // nullptr with `reason` set when there is none.
        Pack const* packFor(std::string const& arch, std::string& reason);
    } // namespace rockebackend
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_ROCKE_ROCKE_RUNTIME_HPP
