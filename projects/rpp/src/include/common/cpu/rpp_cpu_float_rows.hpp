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

#ifndef RPP_CPU_FLOAT_ROWS_HPP
#define RPP_CPU_FLOAT_ROWS_HPP

#include <omp.h>

#include <vector>

#include "rpp_border.hpp"
#include "rpp_cpu_pointwise.hpp"

// Moving image rows between an element type and layout and per-channel float planes in the
// working range, for HOST drivers that compute on float rows.

namespace rpp {

template <>
struct Lanes<vfloat8> {
    static vfloat8 x(int x) {
        return {_mm256_add_ps(_mm256_set1_ps(static_cast<float>(x)),
                              _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7))};
    }
    static vfloat8 load(const float* p) {
        return {_mm256_loadu_ps(p)};
    }
};

inline bool is_pkd3(PlaneSteps s, int channels) {
    return channels == 3 && s.w == 3 && s.c == 1;
}

// Reads w pixels of a row at in into float planes f + c * fStride.
template <typename T>
void load_row_planes(const T* in, PlaneSteps s, int channels, int w, float* f,
                     std::ptrdiff_t fStride) {
    using IO = HostPixelIO<T>;
    T* p = const_cast<T*>(in);  // the load helpers take non-const pointers
    int x = 0;
    if (is_pkd3(s, channels)) {
        constexpr int kPx = IO::kStep3 / 3, kRegs = kPx / 8;
        for (; x + kPx <= w; x += kPx) {
            __m256 v[3 * kRegs];
            IO::load_pkd3(p + 3 * x, v);
            for (int c = 0; c < 3; c++)
                for (int j = 0; j < kRegs; j++)
                    _mm256_storeu_ps(f + c * fStride + x + 8 * j, v[c * kRegs + j]);
        }
    } else if (s.w == 1) {
        for (int c = 0; c < channels; c++) {
            const T* ic = in + c * s.c;
            float* fc = f + c * fStride;
            int xc = 0;
            for (; xc + IO::kStep <= w; xc += IO::kStep) {
                __m256 v[IO::kStep / 8];
                IO::load(const_cast<T*>(ic) + xc, v);
                for (int j = 0; j < IO::kStep / 8; j++) _mm256_storeu_ps(fc + xc + 8 * j, v[j]);
            }
            for (; xc < w; xc++) fc[xc] = IO::to_float(ic[xc]);
        }
        return;
    }
    for (; x < w; x++)
        for (int c = 0; c < channels; c++) f[c * fStride + x] = IO::to_float(in[x * s.w + c * s.c]);
}

// Writes w pixels from float planes f + c * fStride to the row at out, rounded and clamped.
template <typename T>
void store_row_planes(const float* f, std::ptrdiff_t fStride, int channels, int w, T* out,
                      PlaneSteps d) {
    using IO = HostPixelIO<T>;
    int x = 0;
    if (is_pkd3(d, channels)) {
        constexpr int kPx = IO::kStep3 / 3, kRegs = kPx / 8;
        for (; x + kPx <= w; x += kPx) {
            __m256 v[3 * kRegs];
            for (int c = 0; c < 3; c++)
                for (int j = 0; j < kRegs; j++)
                    v[c * kRegs + j] = _mm256_loadu_ps(f + c * fStride + x + 8 * j);
            IO::store_pkd3(out + 3 * x, v);
        }
    } else if (d.w == 1) {
        for (int c = 0; c < channels; c++) {
            T* oc = out + c * d.c;
            const float* fc = f + c * fStride;
            int xc = 0;
            for (; xc + IO::kStep <= w; xc += IO::kStep) {
                __m256 v[IO::kStep / 8];
                for (int j = 0; j < IO::kStep / 8; j++) v[j] = _mm256_loadu_ps(fc + xc + 8 * j);
                IO::store(oc + xc, v);
            }
            for (; xc < w; xc++) oc[xc] = IO::from_float(fc[xc]);
        }
        return;
    }
    for (; x < w; x++)
        for (int c = 0; c < channels; c++)
            out[x * d.w + c * d.c] = IO::from_float(f[c * fStride + x]);
}

// for_each_row with a per-thread scratch row of rowFloats floats: fn(y, buffer).
template <typename Fn>
void for_each_row_buffered(int height, Rpp32u intraThreads, std::size_t rowFloats, const Fn& fn) {
    std::vector<float> buffers(rowFloats * std::max<Rpp32u>(intraThreads, 1));
    for_each_row(height, intraThreads,
                 [&](int y) { fn(y, buffers.data() + rowFloats * omp_get_thread_num()); });
}

// Reads ROI-local row y of src, as border B resolves it, into float planes row + c * planeSize,
// with `pad` columns on each side holding what B reads there. row points at the first padding
// column.
template <BorderMode B, typename T>
void load_padded_row(const T* roiSrc, PlaneSteps s, int channels, RoiXywh r, int pad, int y,
                     float* row, std::ptrdiff_t planeSize) {
    const int pitch = r.w + 2 * pad;
    const int sy = resolve_index<B>(y, r.h);
    if (sy < 0) {
        for (int c = 0; c < channels; c++) std::fill_n(row + c * planeSize, pitch, 0.0f);
        return;
    }
    load_row_planes(roiSrc + sy * s.h, s, channels, r.w, row + pad, planeSize);
    for (int c = 0; c < channels; c++) {
        float* rc = row + c * planeSize + pad;
        for (int i = 1; i <= pad; i++) {
            const int left = resolve_index<B>(-i, r.w);
            const int right = resolve_index<B>(r.w - 1 + i, r.w);
            rc[-i] = left < 0 ? 0.0f : rc[left];
            rc[r.w - 1 + i] = right < 0 ? 0.0f : rc[right];
        }
    }
}

// One image's ROI in the working range as float planes, padded by `pad` on every side with what
// border B reads there.
template <BorderMode B>
struct PaddedPlanes {
    RoiXywh r;
    int channels, pad, pitch;
    std::ptrdiff_t planeSize;
    std::vector<float> data;

    template <typename T>
    PaddedPlanes(const T* src, PlaneSteps s, int channels_, RoiXywh r_, int pad_,
                 Rpp32u intraThreads)
        : r(r_),
          channels(channels_),
          pad(pad_),
          pitch(r_.w + 2 * pad_),
          planeSize(static_cast<std::ptrdiff_t>(pitch) * (r_.h + 2 * pad_)),
          data(planeSize * channels_) {
        const T* roiSrc = src + r.y0 * s.h + r.x0 * s.w;
        for_each_row(r.h + 2 * pad, intraThreads, [&](int py) {
            load_padded_row<B>(roiSrc, s, channels, r, pad, py - pad,
                               data.data() + static_cast<std::ptrdiff_t>(py) * pitch, planeSize);
        });
    }

    // Pixel (x, y) of channel c, ROI-local; -pad <= x, y.
    const float* at(int c, int x, int y) const {
        return data.data() + c * planeSize + static_cast<std::ptrdiff_t>(y + pad) * pitch + x + pad;
    }
};

}  // namespace rpp

#endif  // RPP_CPU_FLOAT_ROWS_HPP
