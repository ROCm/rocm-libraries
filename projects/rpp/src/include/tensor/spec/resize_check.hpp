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

#ifndef RPP_RESIZE_CHECK_HPP
#define RPP_RESIZE_CHECK_HPP

#include "rppdefs.h"

namespace rpp {

// The resize operators support every interpolation type.
inline RppStatus check_resize_interpolation(RpptInterpolationType type) {
    switch (type) {
        case RpptInterpolationType::NEAREST_NEIGHBOR:
        case RpptInterpolationType::BILINEAR:
        case RpptInterpolationType::BICUBIC:
        case RpptInterpolationType::LANCZOS:
        case RpptInterpolationType::GAUSSIAN:
        case RpptInterpolationType::TRIANGULAR:
            return RPP_SUCCESS;
        default:
            return RPP_ERROR_NOT_IMPLEMENTED;
    }
}

}  // namespace rpp

#endif  // RPP_RESIZE_CHECK_HPP
