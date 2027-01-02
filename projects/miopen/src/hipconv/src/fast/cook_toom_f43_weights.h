#pragma once

// The weight-transform kernel of Cook-Toom F(1 × 4, Kh × 3): writes the layer's weight components
// in WMMA operand tiles.
// See docs/algorithms/details/fast/cook-toom-1d-cdna5-layout.md, "Transformed weights".

#include <hip/hip_runtime.h>

#include <cstdint>

#include "fast/cook_toom_f43.h"
#include "fast/cook_toom_f43_nested.h"
#include "types.h"

namespace hipconv::fast
{

inline constexpr int f43_k_block   = 512;
inline constexpr int f43_c_block   = 32;
inline constexpr int f43_tile_rows = 16;
inline constexpr int f43_tile      = f43_tile_rows * f43_c_block; // elements of an operand tile

__host__ __device__ inline int64_t f43_padded_k(int64_t k)
{
    return (k + f43_k_block - 1) / f43_k_block * f43_k_block;
}

__host__ __device__ inline int64_t f43_padded_c(int64_t c)
{
    return (c + f43_c_block - 1) / f43_c_block * f43_c_block;
}

// True when the filter runs as F(3, 4) pieces.
__host__ __device__ inline bool f43_uses_f34(int kw)
{
    return kw > 1 && kw % 3 == 1;
}

// Number of filter pieces of a filter of Kw columns: F(3, 4) pieces when f43_uses_f34(kw), else
// F(4, 3); see "filter piece" in docs/algorithms/details/fast/cook-toom-1d-cdna5-layout.md.
__host__ __device__ inline int f43_pieces(int kw)
{
    return f43_uses_f34(kw) ? (kw - 1 + 2) / 3 : (kw + f43_taps - 1) / f43_taps;
}

// Output columns of a column tile.
__host__ __device__ inline int f43_tile_outputs(int kw)
{
    return f43_uses_f34(kw) ? f34_outputs : f43_outputs;
}

// The 6 weight components of piece j of one filter row; g(x) returns tap x of the row.
template <typename T, typename Tap>
__host__ __device__ inline void f43_piece_weights(Tap&& g, int kw, int j, T (&w)[6])
{
    if(f43_uses_f34(kw))
    {
        T t[4];
        for(int i = 0; i < f34_taps; ++i)
        {
            const int x = 3 * j + i;
            t[i]        = (i == 0 && j > 0) || x >= kw ? T(0) : T(g(x));
        }
        f34_weight_transform(t, w);
        return;
    }
    T t[3];
    for(int i = 0; i < f43_taps; ++i)
    {
        const int x = 3 * j + i;
        t[i]        = x >= kw ? T(0) : T(g(x));
    }
    f43_weight_transform(t, w);
}

// Channels of one piece in the sum over Kh, pieces and C, or of one product of the nested scheme
// (fast/cook_toom_f43_nested.h). With several pieces, each piece's channels fill whole C(128)
// chunks of the cluster kernel, so that no chunk spans two pieces. With `nested`, the cluster
// kernel reduces each product separately, so a product's channels need only fill whole C(32)
// blocks.
__host__ __device__ inline int64_t f43_piece_c(int64_t c, int kw, bool nested)
{
    return !nested && f43_pieces(kw) > 1 ? (c + 127) / 128 * 128 : f43_padded_c(c);
}

// Number of filter pieces, or of products of the nested scheme.
__host__ __device__ inline int f43_passes(int kw, bool nested)
{
    return nested ? f43_nested_products : f43_pieces(kw);
}

// Channel axis of the transformed weights, the reduction channels: piece-major or product-major,
// f43_piece_c channels per piece or product.
__host__ __device__ inline int64_t f43_reduction_c(int64_t c, int kw, bool nested)
{
    return f43_passes(kw, nested) * f43_piece_c(c, kw, nested);
}

// Elements of the transformed weights of a K × Kh × Kw × C filter.
__host__ __device__ inline int64_t
f43_weight_elements(int64_t k, int kh, int kw, int64_t c, bool nested)
{
    return f43_components * kh * f43_padded_k(k) * f43_reduction_c(c, kw, nested);
}

// Offset of element (row r, channel c) in an operand tile.
//
// Channels 16p to 16p + 15 form part p, 512 bytes; lane l = r + 16 ⌊(c mod 16) / 8⌋ holds 8 of them
// at byte 16 l of the part, the order of the operand's registers. bunnies_mi400.hpp's map of this
// layout is device-only and has no inverse; a gfx1250 test checks this function against it.
__host__ __device__ inline int f43_tile_offset(int r, int c)
{
    return c / 16 * 256 + (r + c / 8 % 2 * 16) * 8 + c % 8;
}

// Offset of component i of output channel k, filter row r and reduction channel c in the
// transformed weights of a layer with Kh filter rows and cp reduction channels.
__host__ __device__ inline int64_t
f43_weight_offset(int i, int64_t k, int r, int64_t c, int64_t cp, int kh)
{
    const int64_t kb = k / f43_k_block;
    const int k16    = int(k % f43_k_block / f43_tile_rows);
    const int64_t tile =
        (((kb * f43_components + i) * (cp / f43_c_block) + c / f43_c_block) * kh + r) *
            (f43_k_block / f43_tile_rows) +
        k16;
    return tile * f43_tile + f43_tile_offset(int(k % f43_tile_rows), int(c % f43_c_block));
}

// One thread per (k, r, c) of the padded filter, r the filter row and c the reduction channel. wei
// is K × Kh × Kw × C; out has f43_weight_elements(k, kh, kw, c, nested) elements.
// A template, with an unused parameter, so that several translation units can include this header.
template <int = 0>
__global__ void f43_transform_weights(const fp16_t* __restrict__ wei,
                                      fp16_t* __restrict__ out,
                                      int64_t k,
                                      int kh,
                                      int kw,
                                      int64_t c,
                                      bool nested)
{
    const int64_t pc = f43_piece_c(c, kw, nested);
    const int64_t cp = f43_passes(kw, nested) * pc;
    const int64_t n  = f43_padded_k(k) * kh * cp;
    const int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if(id >= n)
        return;
    const int64_t ci = id % cp;
    const int r      = int(id / cp % kh);
    const int64_t ki = id / cp / kh;
    const int piece  = int(ci / pc);
    const int64_t cc = ci % pc;
    const bool live  = ki < k && cc < c;
    float w[6];
    auto tap = [&](int x) { return live ? float(wei[((ki * kh + r) * kw + x) * c + cc]) : 0.f; };
    if(nested)
        f43_nested_weights(tap, kw, piece, w);
    else
        f43_piece_weights(tap, kw, piece, w);
    for(int i = 0; i < f43_components; ++i)
        out[f43_weight_offset(i, ki, r, ci, cp, kh)] = fp16_t(w[i]);
}

} // namespace hipconv::fast
