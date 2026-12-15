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

#ifndef RPP_HIP_STENCIL_HPP
#define RPP_HIP_STENCIL_HPP

#include <hip/hip_runtime.h>

#include <type_traits>

#include "handle.hpp"
#include "rpp_hip_pointwise.hpp"
#include "rpp_stencil_ops.hpp"

namespace rpp {

// Each thread moves and computes kStencilPx<T> adjacent pixels, one 4-byte word of T per channel;
// a block computes a kStencilTileW<T> x kStencilTileH tile of outputs from an input tile, padded
// by k/2, held in LDS in T with neighbours clamped to the ROI.
constexpr int kStencilThreadsX = 32, kStencilTileH = 8;
template <typename T>
constexpr int kStencilPx = 4 / sizeof(T);
template <typename T>
constexpr int kStencilTileW = kStencilThreadsX * kStencilPx<T>;

// The input tile for kernel size k: rows, words per row, and row pitch in elements.
template <typename T>
struct StencilTile {
    int rows, words, pitch;
    __host__ __device__ explicit StencilTile(int k)
        : rows(kStencilTileH + k - 1),
          words((kStencilTileW<T> + k - 1 + kStencilPx<T> - 1) / kStencilPx<T>),
          pitch(words * kStencilPx<T>) {}
    __host__ __device__ int plane() const {
        return rows * pitch;
    }
};

template <typename T>
__device__ __forceinline__ uint32_t element_bits(T v) {
    if constexpr (sizeof(T) == 1) {
        uint8_t b;
        __builtin_memcpy(&b, &v, 1);
        return b;
    } else if constexpr (sizeof(T) == 2) {
        uint16_t b;
        __builtin_memcpy(&b, &v, 2);
        return b;
    } else {
        uint32_t b;
        __builtin_memcpy(&b, &v, 4);
        return b;
    }
}

// Element q of a word of kStencilPx<T> elements.
template <typename T>
__device__ __forceinline__ T word_element(uint32_t w, int q) {
    const uint32_t b = w >> (8 * sizeof(T) * q);
    T v;
    __builtin_memcpy(&v, &b, sizeof(T));
    return v;
}

// Loads the input tile of every channel, origin at the tile's top-left, into tile + c * plane, one
// word per thread and channel.
template <int C, typename T>
__device__ void load_stencil_tile(const T* img, HipPlaneSteps s, int2 size, int2 origin,
                                  StencilTile<T> g, T* tile) {
    constexpr int P = kStencilPx<T>;
    uint32_t* words = reinterpret_cast<uint32_t*>(tile);
    const int n = g.rows * g.words, planeWords = g.plane() / P, rowWords = g.pitch / P;
    const bool pkd = C == 3 && s.w == 3;
    for (int t = hipThreadIdx_y * kStencilThreadsX + hipThreadIdx_x; t < n;
         t += kStencilThreadsX * kStencilTileH) {
        const int r = t / g.words, j = t - r * g.words, x = origin.x + j * P;
        const T* row = img + min(max(origin.y + r, 0), size.y - 1) * s.h;
        uint32_t w[C] = {};
        if (x >= 0 && x + P <= size.x) {
            if (pkd) {
                T e[C * P];
                __builtin_memcpy(e, row + x * C, sizeof(e));
                static_for<P>([&](auto q) {
                    static_for<C>(
                        [&](auto c) { w[c] |= element_bits(e[q * C + c]) << (8 * sizeof(T) * q); });
                });
            } else {
                static_for<C>([&](auto c) { __builtin_memcpy(&w[c], row + x + c * s.c, 4); });
            }
        } else {
            static_for<P>([&](auto q) {
                const T* p = row + min(max(x + q, 0), size.x - 1) * s.w;
                static_for<C>(
                    [&](auto c) { w[c] |= element_bits(p[c * s.c]) << (8 * sizeof(T) * q); });
            });
        }
        static_for<C>([&](auto c) { words[c * planeWords + r * rowWords + j] = w[c]; });
    }
}

// Stores n (at most kStencilPx<T>) adjacent pixels at o, channel c's elements packed in w[c].
template <int C, typename T>
__device__ void store_stencil_pixels(T* o, HipPlaneSteps d, int n, const uint32_t (&w)[C]) {
    constexpr int P = kStencilPx<T>;
    if (C == 3 && d.w == 3) {
        T e[C * P];
        static_for<P>([&](auto q) {
            static_for<C>([&](auto c) { e[q * C + c] = word_element<T>(w[c], q); });
        });
        if (n >= P) {
            __builtin_memcpy(o, e, sizeof(e));
        } else {
            static_for<P>([&](auto q) {
                if (q < n) static_for<C>([&](auto c) { o[q * C + c] = e[q * C + c]; });
            });
        }
    } else {
        static_for<C>([&](auto c) {
            if (n >= P) {
                __builtin_memcpy(o + c * d.c, &w[c], 4);
            } else {
                static_for<P>([&](auto q) {
                    if (q < n) o[c * d.c + q] = word_element<T>(w[c], q);
                });
            }
        });
    }
}

// Builds makeOp(z) once per block into LDS. Returns false, for the whole block, when the tile lies
// outside the ROI.
template <typename T, typename MakeOp, typename Op>
__device__ bool begin_stencil_block(const T* src, HipPlaneSteps s, const RpptROI* roi,
                                    RpptRoiType roiType, const MakeOp& makeOp, int& z, int2& size,
                                    int2& out, const T*& img, Op& op) {
    z = hipBlockIdx_z;
    size = roi_size(roi, z, roiType);
    out = {static_cast<int>(hipBlockIdx_x) * kStencilTileW<T>,
           static_cast<int>(hipBlockIdx_y) * kStencilTileH};
    if (out.x >= size.x || out.y >= size.y) return false;
    const int2 o = roi_origin(roi, z);
    img = src + z * s.n + o.y * s.h + o.x * s.w;
    if (hipThreadIdx_x == 0 && hipThreadIdx_y == 0) op = makeOp(z);
    return true;
}

// A separable op as a horizontal then a vertical pass, one channel at a time through a float
// buffer of horizontal results; k is a runtime value.
template <int C, typename T, typename MakeOp>
__global__ void stencil_separable_hip_kernel(const T* __restrict__ src, HipPlaneSteps s,
                                             T* __restrict__ dst, HipPlaneSteps d, int k,
                                             const RpptROI* roi, RpptRoiType roiType,
                                             MakeOp makeOp) {
    using Op = std::decay_t<decltype(makeOp(0))>;
    constexpr int P = kStencilPx<T>, TW = kStencilTileW<T>;
    extern __shared__ uint32_t lds[];
    __shared__ Op op;
    int z;
    int2 size, out;
    const T* img;
    if (!begin_stencil_block(src, s, roi, roiType, makeOp, z, size, out, img, op)) return;
    const StencilTile<T> g(k);
    T* in = reinterpret_cast<T*>(lds);
    float* h = reinterpret_cast<float*>(lds + C * g.plane() / P);
    load_stencil_tile<C>(img, s, size, int2{out.x - k / 2, out.y - k / 2}, g, in);
    const int tx = hipThreadIdx_x, ty = hipThreadIdx_y, x = out.x + tx * P, y = out.y + ty;
    uint32_t w[C] = {};
    static_for<C>([&](auto c) {
        __syncthreads();
        const int spanWords = (P + k - 1 + P - 1) / P;
        for (int r = ty; r < g.rows; r += kStencilTileH) {
            const uint32_t* p = lds + (c * g.plane() + r * g.pitch) / P + tx;
            float acc[P] = {};
            for (int u = 0; u < spanWords; u++) {
                const uint32_t word = p[u];
                static_for<P>([&](auto b) {
                    const float v = to_working1(word_element<T>(word, b));
                    static_for<P>([&](auto q) {
                        const int j = u * P + b - q;
                        if (j == 0)
                            acc[q] = op.first(v, 0);
                        else if (j > 0 && j < k)
                            acc[q] = op.step(acc[q], v, j);
                    });
                });
            }
            __builtin_memcpy(h + r * TW + tx * P, acc, sizeof(acc));
        }
        __syncthreads();
        float acc[P];
        const float* p = h + ty * TW + tx * P;
        __builtin_memcpy(acc, p, sizeof(acc));
        static_for<P>([&](auto q) { acc[q] = op.first(acc[q], 0); });
        for (int i = 1; i < k; i++) {
            float v[P];
            __builtin_memcpy(v, p + i * TW, sizeof(v));
            static_for<P>([&](auto q) { acc[q] = op.step(acc[q], v[q], i); });
        }
        static_for<P>([&](auto q) {
            w[c] |= element_bits(from_working1<T>(op.finish(acc[q]))) << (8 * sizeof(T) * q);
        });
    });
    if (x >= size.x || y >= size.y) return;
    store_stencil_pixels<C>(dst + z * d.n + y * d.h + x * d.w, d, size.x - x, w);
}

// The KxK window at p in an LDS tile of row pitch Pitch.
template <int K, int Pitch, typename T>
struct HipTileWindow {
    static constexpr int kSize = K;
    const T* p;
    __device__ float operator()(int i, int j) const {
        return to_working1(p[i * Pitch + j]);
    }
};

// The KxK window of a thread's output Q, from the thread's K tile rows held as NW words each.
template <int K, int Q, int NW, typename T>
struct HipWordWindow {
    static constexpr int kSize = K;
    const uint32_t (&w)[K][NW];
    __device__ float operator()(int i, int j) const {
        constexpr int P = kStencilPx<T>;
        return to_working1(word_element<T>(w[i][(Q + j) / P], (Q + j) % P));
    }
};

template <int K, int C, typename T, typename MakeOp>
__global__ void stencil_window_hip_kernel(const T* __restrict__ src, HipPlaneSteps s,
                                          T* __restrict__ dst, HipPlaneSteps d, const RpptROI* roi,
                                          RpptRoiType roiType, MakeOp makeOp) {
    using Op = std::decay_t<decltype(makeOp(0))>;
    constexpr int P = kStencilPx<T>;
    constexpr int kRows = kStencilTileH + K - 1;
    constexpr int kPitch = (kStencilTileW<T> + K - 1 + P - 1) / P * P;
    constexpr int kPlane = kRows * kPitch;
    __shared__ uint32_t tileWords[C * kPlane / P];
    __shared__ Op op;
    int z;
    int2 size, out;
    const T* img;
    if (!begin_stencil_block(src, s, roi, roiType, makeOp, z, size, out, img, op)) return;
    T* tile = reinterpret_cast<T*>(tileWords);
    load_stencil_tile<C>(img, s, size, int2{out.x - K / 2, out.y - K / 2}, StencilTile<T>(K), tile);
    __syncthreads();
    const int tx = hipThreadIdx_x, ty = hipThreadIdx_y, x = out.x + tx * P, y = out.y + ty;
    if (x >= size.x || y >= size.y) return;
    uint32_t w[C] = {};
    static_for<C>([&](auto c) {
        if constexpr (K <= 5) {
            // Small windows: read each row's words once and take every output's taps from them.
            constexpr int NW = (P + K - 1 + P - 1) / P;
            const uint32_t* p = tileWords + (c * kPlane + ty * kPitch) / P + tx;
            uint32_t rows[K][NW];
            static_for<K>([&](auto i) {
                static_for<NW>([&](auto u) { rows[i][u] = p[i * kPitch / P + u]; });
            });
            static_for<P>([&](auto q) {
                w[c] |= element_bits(from_working1<T>(op(HipWordWindow<K, q, NW, T>{rows})))
                        << (8 * sizeof(T) * q);
            });
        } else {
            const T* p = tile + c * kPlane + ty * kPitch + tx * P;
            for (int q = 0; q < P; q++)
                w[c] |= element_bits(from_working1<T>(op(HipTileWindow<K, kPitch, T>{p + q})))
                        << (8 * sizeof(T) * q);
        }
    });
    store_stencil_pixels<C>(dst + z * d.n + y * d.h + x * d.w, d, size.x - x, w);
}

// A params functor giving every image the same op.
template <typename Op>
struct SameOpHip {
    Op op;
    __host__ __device__ Op operator()(int) const {
        return op;
    }
};

// Applies makeOp(b), a KxK op, over the ROI of every image b, reading neighbours clamped to the
// ROI. The result is written at the dst origin; src and dst layouts may differ. Window ops take k
// in 3/5/7/9.
template <typename T, typename MakeOp>
RppStatus stencil_hip(T* src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc, int k,
                      RpptROIPtr roi, RpptRoiType roiType, Handle& handle, MakeOp makeOp) {
    using Op = std::decay_t<decltype(makeOp(0))>;
    const int channels = static_cast<int>(srcDesc->c);
    if (channels != 1 && channels != 3) return RPP_ERROR_NOT_IMPLEMENTED;
    if constexpr (!is_separable<Op>::value)
        if (k != 3 && k != 5 && k != 7 && k != 9) return RPP_ERROR_NOT_IMPLEMENTED;
    const dim3 block(kStencilThreadsX, kStencilTileH, 1);
    const dim3 grid((dstDesc->w + kStencilTileW<T> - 1) / kStencilTileW<T>,
                    (dstDesc->h + kStencilTileH - 1) / kStencilTileH, dstDesc->n);
    const HipPlaneSteps s = hip_plane_steps(srcDesc), d = hip_plane_steps(dstDesc);
    auto launch = [&](auto channelCount) {
        constexpr int C = decltype(channelCount)::value;
        if constexpr (is_separable<Op>::value) {
            const StencilTile<T> g(k);
            const size_t lds =
                sizeof(T) * C * g.plane() + sizeof(float) * g.rows * kStencilTileW<T>;
            if (lds > 60 * 1024) return RPP_ERROR_NOT_IMPLEMENTED;
            stencil_separable_hip_kernel<C>
                <<<grid, block, lds, handle.GetStream()>>>(src, s, dst, d, k, roi, roiType, makeOp);
        } else {
            with_kernel_size(k, [&](auto K) {
                stencil_window_hip_kernel<K, C>
                    <<<grid, block, 0, handle.GetStream()>>>(src, s, dst, d, roi, roiType, makeOp);
                return 0;
            });
        }
        HIP_CHECK_LAUNCH_RETURN();
        return RPP_SUCCESS;
    };
    return channels == 1 ? launch(std::integral_constant<int, 1>{})
                         : launch(std::integral_constant<int, 3>{});
}

}  // namespace rpp

#endif  // RPP_HIP_STENCIL_HPP
