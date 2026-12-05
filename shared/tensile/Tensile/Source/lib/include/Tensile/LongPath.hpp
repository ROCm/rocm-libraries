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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#pragma once

#include <cstddef>
#include <filesystem>
#include <string>
#include <system_error>

namespace Tensile
{
    // Windows rejects a path of MAX_PATH (260) characters or more unless the
    // system enables long paths and the executable's manifest opts in. A
    // library cannot opt in for the process that loads it, so such a path has
    // to be opened in its \\?\ (verbatim) form: absolute, with single
    // backslash separators.
    constexpr std::size_t windowsMaxPath = 260;

    namespace detail
    {
        // True when the native path string `native` is in the \\?\ form.
        inline bool isVerbatim(std::wstring const& native)
        {
            return native.rfind(L"\\\\?\\", 0) == 0;
        }

        // The form of an absolute, normalized Windows path string that opens past MAX_PATH:
        // unchanged when it is already verbatim or shorter than windowsMaxPath, \\?\UNC\ in
        // place of the leading \\ of a network path, and \\?\ in front of anything else. Kept
        // free of platform calls so it can be unit tested on every platform.
        inline std::wstring verbatimForm(std::wstring const& native)
        {
            if(isVerbatim(native) || native.size() < windowsMaxPath)
                return native;
            if(native.rfind(L"\\\\", 0) == 0)
                return L"\\\\?\\UNC\\" + native.substr(2);
            return L"\\\\?\\" + native;
        }
    } // namespace detail

    // True when `path` is in the \\?\ form, which only wide-path APIs accept.
    inline bool isVerbatimPath(std::filesystem::path const& path)
    {
#ifdef _WIN32
        return detail::isVerbatim(path.native());
#else
        static_cast<void>(path);
        return false;
#endif
    }

    // Returns `path` in a form the standard library can open on this platform.
    // Off Windows, and for shorter paths, that is `path` itself.
    inline std::filesystem::path longPathSafe(std::string const& path)
    {
        std::filesystem::path given(path);
#ifdef _WIN32
        if(isVerbatimPath(given))
            return given;

        std::error_code ec;
        auto            absolute = std::filesystem::absolute(given, ec);
        if(ec)
            return given;
        absolute = absolute.lexically_normal();

        std::wstring const& native = absolute.native();
        if(native.size() < windowsMaxPath)
            return given;
        return std::filesystem::path(detail::verbatimForm(native));
#else
        return given;
#endif
    }
} // namespace Tensile
