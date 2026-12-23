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

#ifndef RPP_DRIVER_STENCIL_TAPS_HPP
#define RPP_DRIVER_STENCIL_TAPS_HPP

// Row-major KxK tap tables of the fixed-weight filters, for HOST and HIP executors.

namespace rpp {

inline constexpr float kEmboss3[9] = {2, 1, 0, 1, 1, -1, 0, -1, -2};
inline constexpr float kEmboss5[25] = {3,  3,  2, 1, 0,  3,  2,  1, 0,  -1, 2,  1, 1,
                                       -1, -2, 1, 0, -1, -2, -3, 0, -1, -2, -3, -3};
inline constexpr float kEmboss7[49] = {
    4,  5,  4,  3, 2, 1, 0,  5,  3,  3,  2, 1, 0,  -1, 4,  3,  2,  1, 0,  -1, -2, 3,  2,  1, 1,
    -1, -2, -3, 2, 1, 0, -1, -2, -3, -4, 1, 0, -1, -2, -3, -3, -5, 0, -1, -2, -3, -4, -5, -4};
inline constexpr float kEmboss9[81] = {
    5,  7,  6,  5,  4,  3,  2,  1,  0,  7,  4,  5,  4,  3,  2,  1,  0,  -1, 6,  5,  3,
    3,  2,  1,  0,  -1, -2, 5,  4,  3,  2,  1,  0,  -1, -2, -3, 4,  3,  2,  1,  1,  -1,
    -2, -3, -4, 3,  2,  1,  0,  -1, -2, -3, -4, -5, 2,  1,  0,  -1, -2, -3, -3, -5, -6,
    1,  0,  -1, -2, -3, -4, -5, -4, -7, 0,  -1, -2, -3, -4, -5, -6, -7, -5};

inline constexpr float kSobel3X[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
inline constexpr float kSobel3Y[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};
inline constexpr float kSobel5X[25] = {-1, -2, 0,  2,  1, -4, -8, 0,  8,  4, -6, -12, 0,
                                       12, 6,  -4, -8, 0, 8,  4,  -1, -2, 0, 2,  1};
inline constexpr float kSobel5Y[25] = {-1, -4, -6, -4, -1, -2, -8, -12, -8, -2, 0, 0, 0,
                                       0,  0,  2,  8,  12, 8,  2,  1,   4,  6,  4, 1};
inline constexpr float kSobel7X[49] = {-1, -4,  -5,  0,   5,   4,  1,  -6, -24, -30, 0,    30,  24,
                                       6,  -15, -60, -75, 0,   75, 60, 15, -20, -80, -100, 0,   100,
                                       80, 20,  -15, -60, -75, 0,  75, 60, 15,  -6,  -24,  -30, 0,
                                       30, 24,  6,   -1,  -4,  -5, 0,  5,  4,   1};
inline constexpr float kSobel7Y[49] = {
    -1,   -6,  -15, -20, -15, -6, -1, -4, -24, -60, -80, -60, -24, -4, -5,  -30, -75,
    -100, -75, -30, -5,  0,   0,  0,  0,  0,   0,   0,   5,   30,  75, 100, 75,  30,
    5,    4,   24,  60,  80,  60, 24, 4,  1,   6,   15,  20,  15,  6,  1};

inline constexpr float kPrewittX[9] = {-1, 0, 1, -1, 0, 1, -1, 0, 1};
inline constexpr float kPrewittY[9] = {-1, -1, -1, 0, 0, 0, 1, 1, 1};

// The emboss table for k = 3, 5, 7 or 9.
inline const float* emboss_taps(int k) {
    return k == 3 ? kEmboss3 : k == 5 ? kEmboss5 : k == 7 ? kEmboss7 : kEmboss9;
}

// The Sobel x (or y) table for k = 3, 5 or 7.
inline const float* sobel_taps(int k, bool y) {
    if (k == 3) return y ? kSobel3Y : kSobel3X;
    if (k == 5) return y ? kSobel5Y : kSobel5X;
    return y ? kSobel7Y : kSobel7X;
}

}  // namespace rpp

#endif  // RPP_DRIVER_STENCIL_TAPS_HPP
