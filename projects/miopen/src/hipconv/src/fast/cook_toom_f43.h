#pragma once

// Transforms of Cook-Toom F(4, 3) and F(3, 4) with the points (0, ±1/√2, ±√2, ∞), shared by the
// convolution kernel, the weight-transform kernel and the test reference, so that all three round
// the components alike. See docs/algorithms/fast/cook-toom-1d-cdna5.md. On these points both share
// one input transform Bᵀ.

#include <hip/hip_runtime.h>

#include <cmath>

namespace hipconv::fast
{

inline constexpr int f43_outputs    = 4;
inline constexpr int f43_taps       = 3;
inline constexpr int f43_components = 6;
inline constexpr int f34_outputs    = 3;
inline constexpr int f34_taps       = 4;

namespace detail
{

// Explicit fused multiply-adds, with contraction off in the transforms: device and host round each
// step once, so their results are bitwise equal.
template <typename T>
__host__ __device__ inline T fma(T a, T b, T c)
{
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_fma(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

__host__ __device__ inline float fma(float a, float b, float c)
{
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_fmaf(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

template <typename T>
struct F43Constants
{
    static constexpr T sqrt2      = T(1.41421356237309504880L);
    static constexpr T half_sqrt2 = T(0.70710678118654752440L);
    static constexpr T two_sqrt2  = T(2.82842712474619009760L);
    static constexpr T sqrt2_3    = T(0.47140452079103168293L); // √2/3
    static constexpr T sqrt2_6    = T(0.23570226039551584147L); // √2/6
    static constexpr T third      = T(0.33333333333333333333L);
    static constexpr T two_thirds = T(0.66666666666666666667L);
    static constexpr T sixth      = T(0.16666666666666666667L);
};

} // namespace detail

// v = Bᵀ d: the 6 input components of a column tile (4 consecutive output columns) from its 6 input
// columns.
template <typename T>
__host__ __device__ inline void f43_input_transform(const T (&d)[6], T (&v)[6])
{
#pragma clang fp contract(off)
    using detail::fma;
    using K   = detail::F43Constants<T>;
    const T a = fma(T(-2), d[2], d[4]);
    const T t = fma(T(-2), d[1], d[3]);
    const T c = fma(T(-0.5), d[2], d[4]);
    const T u = fma(T(-0.5), d[1], d[3]);
    v[0]      = fma(T(-2.5), d[2], d[0] + d[4]);
    v[1]      = fma(K::half_sqrt2, t, a);
    v[2]      = fma(-K::half_sqrt2, t, a);
    v[3]      = fma(K::sqrt2, u, c);
    v[4]      = fma(-K::sqrt2, u, c);
    v[5]      = fma(T(-2.5), d[3], d[1] + d[5]);
}

// w = G g: 6 weight components of one filter row from its 3 taps.
template <typename T>
__host__ __device__ inline void f43_weight_transform(const T (&g)[3], T (&w)[6])
{
#pragma clang fp contract(off)
    using detail::fma;
    using K   = detail::F43Constants<T>;
    const T a = fma(-K::two_thirds, g[0], -K::third * g[2]);
    const T b = K::sqrt2_3 * g[1];
    const T c = fma(K::sixth, g[0], K::third * g[2]);
    const T e = K::sqrt2_6 * g[1];
    w[0]      = g[0];
    w[1]      = a - b;
    w[2]      = a + b;
    w[3]      = c + e;
    w[4]      = c - e;
    w[5]      = g[2];
}

// w = G g for F(3, 4): 6 weight components of one filter row from its 4 taps.
template <typename T>
__host__ __device__ inline void f34_weight_transform(const T (&g)[4], T (&w)[6])
{
#pragma clang fp contract(off)
    using detail::fma;
    using K   = detail::F43Constants<T>;
    const T a = fma(-K::two_thirds, g[0], -K::third * g[2]);
    const T b = fma(K::sqrt2_3, g[1], K::sqrt2_6 * g[3]);
    const T c = fma(K::sixth, g[0], K::third * g[2]);
    const T e = fma(K::sqrt2_6, g[1], K::sqrt2_3 * g[3]);
    w[0]      = g[0];
    w[1]      = a - b;
    w[2]      = a + b;
    w[3]      = c + e;
    w[4]      = c - e;
    w[5]      = g[3];
}

// y = Aᵀ m for F(3, 4): the 3 outputs of a column tile from its 6 products.
template <typename T>
__host__ __device__ inline void f34_output_transform(const T (&m)[6], T (&y)[3])
{
#pragma clang fp contract(off)
    using detail::fma;
    using K   = detail::F43Constants<T>;
    const T p = m[1] + m[2];
    const T q = m[1] - m[2];
    const T r = m[3] + m[4];
    const T s = m[3] - m[4];
    y[0]      = m[0] + p + r;
    y[1]      = K::sqrt2 * fma(T(0.5), q, s);
    y[2]      = fma(T(0.5), fma(T(4), r, p), m[5]);
}

// y = Aᵀ m: the 4 outputs of a column tile from its 6 products.
template <typename T>
__host__ __device__ inline void f43_output_transform(const T (&m)[6], T (&y)[4])
{
#pragma clang fp contract(off)
    using detail::fma;
    using K   = detail::F43Constants<T>;
    const T p = m[1] + m[2];
    const T q = m[1] - m[2];
    const T r = m[3] + m[4];
    const T s = m[3] - m[4];
    y[0]      = m[0] + p + r;
    y[1]      = K::sqrt2 * fma(T(0.5), q, s);
    y[2]      = T(0.5) * fma(T(4), r, p);
    y[3]      = fma(K::two_sqrt2, fma(T(0.125), q, s), m[5]);
}

// The transforms as matrices, for tests and for references computed in higher precision.
inline constexpr long double f43_BT[6][6] = {
    {1, 0, -2.5L, 0, 1, 0},
    {0, -1.41421356237309504880L, -2, 0.70710678118654752440L, 1, 0},
    {0, 1.41421356237309504880L, -2, -0.70710678118654752440L, 1, 0},
    {0, -0.70710678118654752440L, -0.5L, 1.41421356237309504880L, 1, 0},
    {0, 0.70710678118654752440L, -0.5L, -1.41421356237309504880L, 1, 0},
    {0, 1, 0, -2.5L, 0, 1},
};
inline constexpr long double f43_G[6][3] = {
    {1, 0, 0},
    {-0.66666666666666666667L, -0.47140452079103168293L, -0.33333333333333333333L},
    {-0.66666666666666666667L, 0.47140452079103168293L, -0.33333333333333333333L},
    {0.16666666666666666667L, 0.23570226039551584147L, 0.33333333333333333333L},
    {0.16666666666666666667L, -0.23570226039551584147L, 0.33333333333333333333L},
    {0, 0, 1},
};
inline constexpr long double f34_G[6][4] = {
    {1, 0, 0, 0},
    {-0.66666666666666666667L,
     -0.47140452079103168293L,
     -0.33333333333333333333L,
     -0.23570226039551584147L},
    {-0.66666666666666666667L,
     0.47140452079103168293L,
     -0.33333333333333333333L,
     0.23570226039551584147L},
    {0.16666666666666666667L,
     0.23570226039551584147L,
     0.33333333333333333333L,
     0.47140452079103168293L},
    {0.16666666666666666667L,
     -0.23570226039551584147L,
     0.33333333333333333333L,
     -0.47140452079103168293L},
    {0, 0, 0, 1},
};
inline constexpr long double f34_AT[3][6] = {
    {1, 1, 1, 1, 1, 0},
    {0,
     0.70710678118654752440L,
     -0.70710678118654752440L,
     1.41421356237309504880L,
     -1.41421356237309504880L,
     0},
    {0, 0.5L, 0.5L, 2, 2, 1},
};
inline constexpr long double f43_AT[4][6] = {
    {1, 1, 1, 1, 1, 0},
    {0,
     0.70710678118654752440L,
     -0.70710678118654752440L,
     1.41421356237309504880L,
     -1.41421356237309504880L,
     0},
    {0, 0.5L, 0.5L, 2, 2, 0},
    {0,
     0.35355339059327376220L,
     -0.35355339059327376220L,
     2.82842712474619009760L,
     -2.82842712474619009760L,
     1},
};

} // namespace hipconv::fast
