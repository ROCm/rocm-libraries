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

#include "rocke_runtime.hpp"
#include "rocke_rreduce_rule.hpp"

namespace hiptensor
{
    namespace rockebackend
    {
        Pack const* packFor(std::string const& arch, std::string& reason)
        {
            static kpack::PackLocation const location = [] {
                kpack::PackLocation l;
                l.backendName  = "rocKE";
                l.fileName     = "rocke.htpk";
                l.pathVariable = "HIPTENSOR_ROCKE_PACK_PATH";
#ifdef HIPTENSOR_ROCKE_PACK_RELATIVE_DIR
                l.relativeDir = HIPTENSOR_ROCKE_PACK_RELATIVE_DIR;
#endif
#ifdef HIPTENSOR_ROCKE_PACK_INSTALL_DIR
                l.installDir = HIPTENSOR_ROCKE_PACK_INSTALL_DIR;
#endif
#ifdef HIPTENSOR_ROCKE_PACK_BUILD_DIR
                l.buildDir = HIPTENSOR_ROCKE_PACK_BUILD_DIR;
#endif
                // the tuned reduction routes: a malformed record would silently change the choice
                l.checkRoutes = [](std::map<std::string, std::string> const& routes) {
                    auto const why = rrule::rCheckRoutes(routes);
                    return why.empty() ? why : "reduction routes: " + why;
                };
                return l;
            }();
            return kpack::packFor(location, arch, reason);
        }
    } // namespace rockebackend
} // namespace hiptensor
