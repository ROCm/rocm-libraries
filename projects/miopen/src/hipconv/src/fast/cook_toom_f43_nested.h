#pragma once

// The nested scheme of Cook-Toom F(4, 3) and F(3, 4) for filters of 5 to 8 columns.
//
// docs/algorithms/fast/cook-toom-nested-rows.md describes the algorithm. In this file and the
// cook_toom_f43 sources, the document's products m₁, m₂, m₃ are products 0, 1, 2, and its outputs
// M₁, M₂, M₃ are M₀, M₁, M₂.
//
// F(2, 2) with the points (0, −1, ∞) runs across the even and odd columns of a filter row g. Its
// three products, 0, 1 and 2, are correlations of L = ⌈Kw/2⌉ taps, each computed with F(4, 3), or
// with F(3, 4) when L = 4. Let x be the input row, zero outside the image, let pad be the left
// padding, and let gₑ[J] = g[2J] and gₒ[J] = g[2J + 1]. Product p correlates the input sequence sₚ
// with a filter:
//
//   s₀[l] = x(2l − pad) − x(2l + 1 − pad),      filter gₑ
//   s₁[l] = x(2l + 1 − pad),                    filter gₑ + gₒ
//   s₂[l] = x(2l + 1 − pad) − x(2l + 2 − pad),  filter −gₒ
//
// With Mₚ[I] output column I of product p, output column 2I is M₀[I] + M₁[I], and output column
// 2I + 1 is M₁[I] + M₂[I].

#include <hip/hip_runtime.h>

#include "cook_toom_f43.h"

namespace hipconv::fast
{

inline constexpr int f43_nested_products = 3;

// Taps of each product's filter.
__host__ __device__ inline int f43_nested_taps(int kw)
{
    return (kw + 1) / 2;
}

// True when the products run as F(3, 4), else F(4, 3).
__host__ __device__ inline bool f43_nested_uses_f34(int kw)
{
    return f43_nested_taps(kw) == f34_taps;
}

// Output columns of a column tile, each in one polyphase component of the output.
__host__ __device__ inline int f43_nested_tile_outputs(int kw)
{
    return f43_nested_uses_f34(kw) ? f34_outputs : f43_outputs;
}

// Columns of the even (parity 0) or odd (parity 1) polyphase component of an output row of q
// columns.
__host__ __device__ inline int64_t f43_nested_columns(int64_t q, int parity)
{
    return (q + 1 - parity) / 2;
}

// Column tiles per output row, which cover the even polyphase component, the larger of the two.
__host__ __device__ inline int64_t f43_nested_column_tiles(int64_t q, int kw)
{
    const int to = f43_nested_tile_outputs(kw);
    return (f43_nested_columns(q, 0) + to - 1) / to;
}

// Element l of product `prod`'s input sequence is f43_nested_input(prod, x(o), x(o + 1)), where
// o = 2l − pad + f43_nested_input_offset(prod).
__host__ __device__ inline int f43_nested_input_offset(int prod)
{
    return prod == 0 ? 0 : 1;
}

template <typename T>
__host__ __device__ inline T f43_nested_input(int prod, T a, T b)
{
    return prod == 1 ? a : a - b;
}

// The L taps of product `prod`'s filter, zero past L; g(j) returns tap j of a filter row of kw
// taps.
template <typename T, typename Tap>
__host__ __device__ inline void f43_nested_filter(Tap&& g, int kw, int prod, T (&f)[4])
{
    const int taps = f43_nested_taps(kw);
    for(int j = 0; j < f34_taps; ++j)
    {
        const T ge = j < taps ? T(g(2 * j)) : T(0);
        const T go = j < taps && 2 * j + 1 < kw ? T(g(2 * j + 1)) : T(0);
        // 0 − gₒ makes a zero tap +0, as in the other products' filters, so that equal weights have
        // equal bits.
        f[j] = prod == 0 ? ge : prod == 1 ? ge + go : T(0) - go;
    }
}

// The 6 weight components of product `prod` of one filter row.
template <typename T, typename Tap>
__host__ __device__ inline void f43_nested_weights(Tap&& g, int kw, int prod, T (&w)[6])
{
    T f[4];
    f43_nested_filter(g, kw, prod, f);
    if(f43_nested_uses_f34(kw))
        f34_weight_transform(f, w);
    else
    {
        const T f3[3] = {f[0], f[1], f[2]};
        f43_weight_transform(f3, w);
    }
}

// True when component i of product `prod` has zero weights for every filter: the ∞ component of
// product 2 when Kw is odd, because that product's last tap −gₒ[L − 1] lies past the filter.
__host__ __device__ inline bool f43_nested_zero_component(int kw, int prod, int i)
{
    return kw % 2 == 1 && prod == 2 && i == f43_components - 1;
}

} // namespace hipconv::fast
