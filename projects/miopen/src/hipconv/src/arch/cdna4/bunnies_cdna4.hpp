#pragma once

#include "bunnies.hpp"
#include "bunnies_cdna4_info.hpp"
#include "detail.h"

#include <bit>
#include <cstddef>
#include <type_traits>

namespace bunnies
{

struct arch_cdna4
{
    static constexpr int wave_size         = cdna4_info::wave_size;
    static constexpr std::size_t lds_bytes = cdna4_info::lds_bytes;

    using buffer_t = __amdgpu_buffer_rsrc_t;

    // Batch is the independent MFMA blocks a wave runs at once, 1 for full-wave shapes.
    //
    // Rows/Cols stay per-block and the map flattens the block into the batched axis.
    template <fpfmt Fmt, int Rows, int Cols, use Use, int Batch = 1>
    struct map_fun;
    template <>
    struct map_fun<fpfmt::e4m3, 16, 128, use::A>
    {
        __device__ static constexpr auto map(std::array<int, 2> const& x) -> std::array<int, 2>
        {
            return {x[0] % 16, x[0] / 16 * 16 ^ x[1] / 16 * 64 ^ x[1] % 16};
        }
    };
    template <>
    struct map_fun<fpfmt::e4m3, 128, 16, use::B>
    {
        __device__ static constexpr auto map(std::array<int, 2> const& x) -> std::array<int, 2>
        {
            return {x[0] / 16 * 16 ^ x[1] / 16 * 64 ^ x[1] % 16, x[0] % 16};
        }
    };
    // 16-deep A, reached as the compressed base of the 1:4 staging operand: one 2-VGPR
    // block, so a lane-group holds a run of 4.
    template <fpfmt Fmt>
    requires(is_16bit<Fmt> || Fmt == fpfmt::e8m10) struct map_fun<Fmt, 16, 16, use::A>
    {
        __device__ static constexpr auto map(std::array<int, 2> const& x) -> std::array<int, 2>
        {
            return {x[0] % 16, x[0] / 16 * 4 ^ x[1]};
        }
    };
    template <fpfmt Fmt>
    requires(is_16bit<Fmt> || Fmt == fpfmt::e8m10) struct map_fun<Fmt, 16, 32, use::A>
    {
        __device__ __host__ static constexpr auto
        map(std::array<int, 2> const& x) -> std::array<int, 2>
        {
            return {x[0] % 16, x[0] / 16 * 8 ^ x[1]};
        }
    };
    template <fpfmt Fmt>
    requires(is_16bit<Fmt> || Fmt == fpfmt::e8m10) struct map_fun<Fmt, 32, 16, use::B>
    {
        __device__ __host__ static constexpr auto
        map(std::array<int, 2> const& x) -> std::array<int, 2>
        {
            return {x[0] / 16 * 8 ^ x[1], x[0] % 16};
        }
    };
    // The mfma_f32_32x32x16 operand layout (CDNA4 ISA 7.5.1).
    // Lane L holds row (A) or column (B) L % 32, at depths 8 × (L / 32) to 8 × (L / 32) + 7.
    template <fpfmt Fmt>
    requires(is_16bit<Fmt>) struct map_fun<Fmt, 32, 16, use::A>
    {
        __device__ __host__ static constexpr auto
        map(std::array<int, 2> const& x) -> std::array<int, 2>
        {
            return {x[0] % 32, x[0] / 32 * 8 ^ x[1]};
        }
    };
    template <fpfmt Fmt>
    requires(is_16bit<Fmt>) struct map_fun<Fmt, 16, 32, use::B>
    {
        __device__ __host__ static constexpr auto
        map(std::array<int, 2> const& x) -> std::array<int, 2>
        {
            return {x[0] / 32 * 8 ^ x[1], x[0] % 32};
        }
    };
    // The 32 × 32 accumulator layout.
    // Item v of lane L is row 8 × (v / 4) + 4 × (L / 32) + v % 4, column L % 32.
    template <fpfmt Fmt>
    requires(is_16bit<Fmt> || Fmt == fpfmt::e8m23) struct map_fun<Fmt, 32, 32, use::Acc>
    {
        __device__ __host__ static constexpr auto
        map(std::array<int, 2> const& x) -> std::array<int, 2>
        {
            return {x[1] / 4 * 8 ^ x[0] / 32 * 4 ^ x[1] % 4, x[0] % 32};
        }
    };
    // smfmac_16x16x64 B (CDNA4 ISA 7.5.1.3): two stacked 32-deep halves, each laid out
    // like the dense 32x16 operand -- k = 32*(item/8) + 8*(L/16) + item%8, n = L%16.
    template <fpfmt Fmt>
    requires(is_16bit<Fmt> || Fmt == fpfmt::e8m10) struct map_fun<Fmt, 64, 16, use::B>
    {
        __device__ static constexpr auto map(std::array<int, 2> const& x) -> std::array<int, 2>
        {
            return {x[1] / 8 * 32 ^ x[0] / 16 * 8 ^ x[1] % 8, x[0] % 16};
        }
    };
    template <fpfmt Fmt>
    requires(is_16bit<Fmt> || Fmt == fpfmt::e8m10) struct map_fun<Fmt, 16, 16, use::Acc>
    {
        __device__ static constexpr auto map(std::array<int, 2> const& x) -> std::array<int, 2>
        {
            return {x[0] / 16 * 4 ^ x[1], x[0] % 16};
        }
    };
    template <>
    struct map_fun<fpfmt::e8m23, 16, 16, use::Acc>
    {
        __device__ static constexpr auto map(std::array<int, 2> const& x) -> std::array<int, 2>
        {
            return {x[0] / 16 * 4 ^ x[1], x[0] % 16};
        }
    };
    // V_MFMA_F32_4X4X4 (CDNA4 ISA 7.5.1.1): 16 batched 4x4x4 blocks, one per group of
    // 4 lanes, so flattening the block into the batched axis makes that axis the lane.
    template <fpfmt Fmt>
    requires(is_16bit<Fmt>) struct map_fun<Fmt, 4, 4, use::A, 16>
    {
        __device__ static constexpr auto map(std::array<int, 2> const& x) -> std::array<int, 2>
        {
            return {x[0], x[1]};
        }
    };
    template <fpfmt Fmt>
    requires(is_16bit<Fmt>) struct map_fun<Fmt, 4, 4, use::B, 16>
    {
        __device__ static constexpr auto map(std::array<int, 2> const& x) -> std::array<int, 2>
        {
            return {x[1], x[0]};
        }
    };

    template <fpfmt Fmt, int Rows, int Cols, use Use, int Batch = 1>
    struct matrix
    {
        using arch                     = arch_cdna4;
        static constexpr fpfmt fmt     = Fmt;
        static constexpr int rows      = Rows;
        static constexpr int cols      = Cols;
        static constexpr use use_      = Use;
        static constexpr int batch     = Batch;
        static constexpr int num_items = Rows * Cols * Batch / wave_size;

        using base_storage_t = base_storage_type_t<fmt>;
        using storage_t      = storage_type_t<fmt, num_items>;
        storage_t data;

        __device__ __host__ static constexpr auto
        map(std::array<int, 2> const& x) -> std::array<int, 2>
        {
            return map_fun<Fmt, Rows, Cols, Use, Batch>::map(x);
        }
    };

    // A 16-bit 32 × 32 accumulator laid out for 16-byte stores of 8-row runs.
    //
    // Item v of lane L is row 8 × (2 × (L / 16 % 2) + L / 32) + v % 8, column
    // 16 × (v / 8) + L % 16. Where rows are the unit-stride dimension, a 16-byte store per run
    // writes 64 contiguous bytes of each of 16 columns.
    template <fpfmt Fmt>
    requires(is_16bit<Fmt>) struct acc32_row_runs : private matrix<Fmt, 32, 32, use::Acc>
    {
        using base = matrix<Fmt, 32, 32, use::Acc>;

        using base::cols;
        using base::data;
        using base::fmt;
        using base::num_items;
        using base::rows;
        using typename base::arch;
        using typename base::base_storage_t;

        __device__ __host__ static constexpr auto
        map(std::array<int, 2> const& x) -> std::array<int, 2>
        {
            return {8 * (x[0] / 16 % 2 * 2 + x[0] / 32) + x[1] % 8, 16 * (x[1] / 8) + x[0] % 16};
        }
    };

    template <int Rows, int Cols, use Use, int Batch>
    struct matrix<fpfmt::e8m10_e8m7x2split, Rows, Cols, Use, Batch>
    {
        using arch                     = arch_cdna4;
        static constexpr fpfmt fmt     = fpfmt::e8m10_e8m7x2split;
        static constexpr int rows      = Rows;
        static constexpr int cols      = Cols;
        static constexpr use use_      = Use;
        static constexpr int batch     = Batch;
        static constexpr int num_items = Rows * Cols * Batch / wave_size;

        // The two bf16 planes, x ~ big + small, each a regular e8m7 matrix of this shape: the
        // views bunnies::plane<0> / plane<1> hand out, and what load_tile / the MFMAs consume.
        static constexpr int num_planes = 2;
        using plane_matrix              = matrix<fpfmt::e8m7, Rows, Cols, Use, Batch>;
        using storage_t                 = typename plane_matrix::storage_t;
        static_assert(plane_matrix::num_items == num_items);
        std::array<plane_matrix, num_planes> planes;
    };

    // A structured-sparse operand: compressed values plus their sparsity index.
    //
    // Storage is the dense compressed matrix (K scaled by the compression ratio), while
    // rows/cols advertise the logical shape. `idx` follows the smfmac Src2 encoding: one
    // nibble per group, holding the 2-bit in-group position of each of its live slots.
    // The 1:4 staging form keeps that nibble spacing, so the cast to 2:4 copies it as is (the
    // tf32 split cast shifts it up one field instead; see matrix_cast).
    template <fpfmt Fmt, int Rows, int Cols, use Use, sparsity Sprs>
    struct sparse_matrix
        : private matrix<Fmt, Rows, Cols * live_per_group(Sprs) / sparsity_group_size(Sprs), Use>
    {
        static constexpr int live_per_grp    = live_per_group(Sprs);
        static constexpr int group_size      = sparsity_group_size(Sprs);
        static constexpr int compressed_cols = Cols * live_per_grp / group_size;
        using base                           = matrix<Fmt, Rows, compressed_cols, Use>;
        static constexpr int cols            = Cols;

        using base::data;
        using base::fmt;
        using base::num_items;
        using typename base::arch;
        using typename base::base_storage_t;

        uint32_t idx;

        // (lane,item) -> (row, compressed col): the compressed matrix's own layout, so
        // load_tile / store_tile drive a sparse tile exactly like a dense one. The
        // logical column additionally needs the index field; see to_logical.
        __device__ static constexpr auto map(std::array<int, 2> const& x) -> std::array<int, 2>
        {
            return base::map(x);
        }

        // In-group position of compressed item `item`.
        //
        // Position fields sit at a fixed group_size / live_per_grp bit stride: 2 for 2:4
        // (both slots share a nibble), 4 for 1:4 (one slot leaves its nibble half empty).
        __device__ auto position(int item) const -> int
        {
            return (idx >> (group_size / live_per_grp * item)) & 3;
        }

        // (lane,item) -> logical (row, col), i.e. `map` composed with the index.
        __device__ auto to_logical(std::array<int, 2> const& x) const -> std::array<int, 2>
        {
            const auto coord = map(x);
            return {coord[0], coord[1] / live_per_grp * group_size + position(x[1])};
        }

        // Fill every compressed slot, map-driven like load_tile.
        //
        // `pos(row, group)` picks the live position within the group; `value` then
        // supplies the element at the resulting logical coordinate.
        template <typename Pos, typename Value>
        __device__ void fill(Pos&& pos, Value&& value)
        {
            static_assert(Sprs == sparsity::n1of4, "fill places one live value per group");
            const int lane = lane_id();
            idx            = 0;
            static_for<base::num_items>([&]<int item>() {
                const auto coord = map({lane, item});
                const int p      = pos(coord[0], coord[1]);
                idx |= p << (4 * item);
                this->data[item] = value(coord[0], coord[1] * group_size + p);
            });
        }
    };

    // The tf32 split of a 2:4 operand. Splitting is per-element, so both halves keep the
    // source's pattern and its index: one `idx` serves all three MFMAs. MMA-only, so it
    // carries no layout and no fill.
    template <int Rows, int Cols, use Use>
    struct sparse_matrix<fpfmt::e8m10_e8m7x2split, Rows, Cols, Use, sparsity::n2of4>
    {
        using arch                           = arch_cdna4;
        static constexpr fpfmt fmt           = fpfmt::e8m10_e8m7x2split;
        static constexpr int live_per_grp    = live_per_group(sparsity::n2of4);
        static constexpr int group_size      = sparsity_group_size(sparsity::n2of4);
        static constexpr int compressed_cols = Cols * live_per_grp / group_size;
        static constexpr int rows            = Rows;
        static constexpr int cols            = Cols;
        static constexpr use use_            = Use;
        static constexpr int num_items       = Rows * compressed_cols / wave_size;

        // The two bf16 planes of the compressed values, each a regular dense e8m7 matrix; the
        // index stays here, shared by both.
        static constexpr int num_planes = 2;
        using plane_matrix              = matrix<fpfmt::e8m7, Rows, compressed_cols, Use>;
        using storage_t                 = typename plane_matrix::storage_t;
        static_assert(plane_matrix::num_items == num_items);
        std::array<plane_matrix, num_planes> planes;
        uint32_t idx;
    };

    // 1:4 -> 2:4: spread each live value into the even slot of its 2:4 slot pair.
    //
    // Lane-local by construction (the 1:4 layout is the 2:4 one pulled back along
    // item -> 2*item) and the nibble spacing matches, so the index copies verbatim.
    // The zero padding slot keeps position 0, which may name the same dense column as
    // the live slot; harmless because its value is zero.
    template <fpfmt Fmt, int Rows, int Cols, use Use>
    inline __device__ static void
    matrix_cast(sparse_matrix<Fmt, Rows, Cols, Use, sparsity::n2of4>& dest,
                sparse_matrix<Fmt, Rows, Cols, Use, sparsity::n1of4> const& src)
    {
        using src_t  = sparse_matrix<Fmt, Rows, Cols, Use, sparsity::n1of4>;
        using elem_t = base_storage_type_t<Fmt>;
        static_for<src_t::num_items>([&]<int item>() {
            dest.data[2 * item]     = src.data[item];
            dest.data[2 * item + 1] = elem_t(0);
        });
        dest.idx = src.idx;
    }

    // A 2:4 fp32 operand to its split form; the pattern is untouched, so the index carries over.
    template <int Rows, int Cols, use Use>
    inline __device__ static void
    matrix_cast(sparse_matrix<fpfmt::e8m10_e8m7x2split, Rows, Cols, Use, sparsity::n2of4>& dest,
                sparse_matrix<fpfmt::e8m10, Rows, Cols, Use, sparsity::n2of4> const& src)
    {
        const auto pair     = fp32xN_to_bf16_pair(src.data);
        plane<0>(dest).data = pair.big;
        plane<1>(dest).data = pair.small;
        dest.idx            = src.idx;
    }

    // The tf32 form of the 1:4 -> 2:4 spread above, straight to the split the MFMA takes so the
    // intermediate fp32 2:4 operand never occupies registers. Unlike the spread above, the live
    // value takes the odd slot, the high half of each dword, which is the layout
    // fp32xN_to_bf16_pair_hi produces. Its position moves up to the odd slot's field of the
    // nibble, and the zero padding slot takes position 0.
    template <int Rows, int Cols, use Use>
    inline __device__ static void
    matrix_cast(sparse_matrix<fpfmt::e8m10_e8m7x2split, Rows, Cols, Use, sparsity::n2of4>& dest,
                sparse_matrix<fpfmt::e8m10, Rows, Cols, Use, sparsity::n1of4> const& src)
    {
        const auto pair     = fp32xN_to_bf16_pair_hi(src.data);
        plane<0>(dest).data = pair.big;
        plane<1>(dest).data = pair.small;
        dest.idx            = src.idx << 2;
    }

    // Every format except tf32 computes on its storage fragment, so a kernel that splits `data`
    // (loaded) from a compute operand can cast unconditionally and only tf32 pays a real
    // conversion; here the two coincide.
    template <fpfmt Fmt, int Rows, int Cols, use Use, int Batch>
    inline __device__ static void matrix_cast(matrix<Fmt, Rows, Cols, Use, Batch>& dest,
                                              matrix<Fmt, Rows, Cols, Use, Batch> const& src)
    {
        dest.data = src.data;
    }

    template <fpfmt Fmt>
    requires(is_16bit<Fmt> || Fmt == fpfmt::e8m10) inline __device__
        static void matrix_cast(matrix<Fmt, 16, 16, use::Acc>& dest,
                                matrix<fpfmt::e8m23, 16, 16, use::Acc> const& src)
    {
        dest.data = packed_convert<base_storage_type_t<Fmt>>(src.data);
    }

    template <fpfmt Fmt>
    requires(is_16bit<Fmt>) inline __device__
        static void matrix_cast(matrix<Fmt, 32, 32, use::Acc>& dest,
                                matrix<fpfmt::e8m23, 32, 32, use::Acc> const& src)
    {
        dest.data = packed_convert<base_storage_type_t<Fmt>>(src.data);
    }

    // Narrows, then permutes lanes into acc32_row_runs' layout.
    //
    // permlane32_swap exchanges dwords (0, 2), (1, 3), (4, 6) and (5, 7) between lanes 0-31 and
    // 32-63, and permlane16_swap dwords i and 4 + i between adjacent 16-lane groups.
    template <fpfmt Fmt>
    requires(is_16bit<Fmt>) inline __device__
        static void matrix_cast(acc32_row_runs<Fmt>& dest,
                                matrix<fpfmt::e8m23, 32, 32, use::Acc> const& src)
    {
        matrix<Fmt, 32, 32, use::Acc> narrow;
        matrix_cast(narrow, src);
        auto w = std::bit_cast<std::array<uint32_t, 8>>(narrow.data);
#pragma unroll
        for(int i = 0; i < 2; ++i)
        {
            const auto lo = __builtin_amdgcn_permlane32_swap(w[i], w[2 + i], false, false);
            w[i]          = lo[0];
            w[2 + i]      = lo[1];
            const auto hi = __builtin_amdgcn_permlane32_swap(w[4 + i], w[6 + i], false, false);
            w[4 + i]      = hi[0];
            w[6 + i]      = hi[1];
        }
#pragma unroll
        for(int i = 0; i < 4; ++i)
        {
            const auto x = __builtin_amdgcn_permlane16_swap(w[i], w[4 + i], false, false);
            w[i]         = x[0];
            w[4 + i]     = x[1];
        }
        dest.data = std::bit_cast<decltype(dest.data)>(w);
    }

    // Converts two mfma_f32_32x32x16 A operands, a 32 × 32 tile, into two mfma_f32_16x16x32 A
    // operands, the tile's 16-row halves, by exchanging lanes.
    template <fpfmt Fmt>
    requires(is_16bit<Fmt>) inline __device__
        static void matrix_cast(reg_tile<matrix<Fmt, 16, 32, use::A>, 2, 1>& dest,
                                reg_tile<matrix<Fmt, 32, 16, use::A>, 1, 2> const& src)
    {
        auto x = std::bit_cast<std::array<uint32_t, 4>>(src.block(0, 0).data);
        auto y = std::bit_cast<std::array<uint32_t, 4>>(src.block(0, 1).data);
#pragma unroll
        for(int i = 0; i < 4; ++i)
        {
            const auto h = __builtin_amdgcn_permlane32_swap(x[i], y[i], false, false);
            const auto q = __builtin_amdgcn_permlane16_swap(h[0], h[1], false, false);
            x[i]         = q[0];
            y[i]         = q[1];
        }
        using storage         = decltype(dest.block(0, 0).data);
        dest.block(0, 0).data = std::bit_cast<storage>(x);
        dest.block(1, 0).data = std::bit_cast<storage>(y);
    }

    // Shape-agnostic, so 16x32 A, 32x16 B and smfmac's 64x16 B share one definition.
    template <int Rows, int Cols, use Use>
    inline __device__ static void
    matrix_cast(matrix<fpfmt::e8m10_e8m7x2split, Rows, Cols, Use>& dest,
                matrix<fpfmt::e8m10, Rows, Cols, Use> const& src)
    {
        const auto pair     = fp32xN_to_bf16_pair(src.data);
        plane<0>(dest).data = pair.big;
        plane<1>(dest).data = pair.small;
    }

    template <uint32_t flags = 0>
    struct mma
    {
        __device__ static void wmma(matrix<fpfmt::e8m23, 16, 16, use::Acc>& d,
                                    matrix<fpfmt::e5m10, 16, 32, use::A>& a,
                                    matrix<fpfmt::e5m10, 32, 16, use::B>& b,
                                    matrix<fpfmt::e8m23, 16, 16, use::Acc>& c)
        {
            d.data = __builtin_amdgcn_mfma_f32_16x16x32_f16(a.data, b.data, c.data, 0, 0, 0);
        }
        __device__ static void wmma(matrix<fpfmt::e8m23, 16, 16, use::Acc>& d,
                                    matrix<fpfmt::e8m7, 16, 32, use::A>& a,
                                    matrix<fpfmt::e8m7, 32, 16, use::B>& b,
                                    matrix<fpfmt::e8m23, 16, 16, use::Acc>& c)
        {
            d.data = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a.data, b.data, c.data, 0, 0, 0);
        }
        __device__ static void wmma(matrix<fpfmt::e8m23, 32, 32, use::Acc>& d,
                                    matrix<fpfmt::e5m10, 32, 16, use::A>& a,
                                    matrix<fpfmt::e5m10, 16, 32, use::B>& b,
                                    matrix<fpfmt::e8m23, 32, 32, use::Acc>& c)
        {
            d.data = __builtin_amdgcn_mfma_f32_32x32x16_f16(a.data, b.data, c.data, 0, 0, 0);
        }
        __device__ static void wmma(matrix<fpfmt::e8m23, 32, 32, use::Acc>& d,
                                    matrix<fpfmt::e8m7, 32, 16, use::A>& a,
                                    matrix<fpfmt::e8m7, 16, 32, use::B>& b,
                                    matrix<fpfmt::e8m23, 32, 32, use::Acc>& c)
        {
            d.data = __builtin_amdgcn_mfma_f32_32x32x16_bf16(a.data, b.data, c.data, 0, 0, 0);
        }
        __device__ static void wmma(matrix<fpfmt::e8m23, 16, 16, use::Acc>& d,
                                    matrix<fpfmt::e8m10_e8m7x2split, 16, 32, use::A>& a,
                                    matrix<fpfmt::e8m10_e8m7x2split, 32, 16, use::B>& b,
                                    matrix<fpfmt::e8m23, 16, 16, use::Acc>& c)
        {
            d.data = __builtin_amdgcn_mfma_f32_16x16x32_bf16(
                plane<0>(a).data, plane<0>(b).data, c.data, 0, 0, 0);
            d.data = __builtin_amdgcn_mfma_f32_16x16x32_bf16(
                plane<1>(a).data, plane<0>(b).data, d.data, 0, 0, 0);
            d.data = __builtin_amdgcn_mfma_f32_16x16x32_bf16(
                plane<0>(a).data, plane<1>(b).data, d.data, 0, 0, 0);
        }
        __device__ static void wmma(matrix<fpfmt::e8m23, 16, 16, use::Acc>& d,
                                    matrix<fpfmt::e8m10, 16, 32, use::A>& a,
                                    matrix<fpfmt::e8m10, 32, 16, use::B>& b,
                                    matrix<fpfmt::e8m23, 16, 16, use::Acc>& c)
        {
            matrix<fpfmt::e8m10_e8m7x2split, 16, 32, use::A> a_split;
            matrix<fpfmt::e8m10_e8m7x2split, 32, 16, use::B> b_split;
            matrix_cast(a_split, a);
            matrix_cast(b_split, b);
            wmma(d, a_split, b_split, c);
        }
        __device__ static void wmma(matrix<fpfmt::e8m23, 16, 16, use::Acc>& d,
                                    matrix<fpfmt::e4m3, 16, 128, use::A>& a,
                                    matrix<fpfmt::e4m3, 128, 16, use::B>& b,
                                    matrix<fpfmt::e8m23, 16, 16, use::Acc>& c)
        {
            constexpr int scale = 0;
            d.data =
                __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(std::bit_cast<int32x8>(a.data),
                                                                 std::bit_cast<int32x8>(b.data),
                                                                 c.data,
                                                                 0,
                                                                 0,
                                                                 0,
                                                                 scale,
                                                                 0,
                                                                 scale);
        }
        // Batched 4x4x4. The 16 blocks are independent, so the batch carries whatever
        // axis the caller has spare -- the channel, for depthwise, which needs no padding.
        __device__ static void wmma(matrix<fpfmt::e8m23, 4, 4, use::Acc, 16>& d,
                                    matrix<fpfmt::e5m10, 4, 4, use::A, 16>& a,
                                    matrix<fpfmt::e5m10, 4, 4, use::B, 16>& b,
                                    matrix<fpfmt::e8m23, 4, 4, use::Acc, 16>& c)
        {
            d.data = __builtin_amdgcn_mfma_f32_4x4x4f16(a.data, b.data, c.data, 0, 0, 0);
        }
        __device__ static void wmma(matrix<fpfmt::e8m23, 4, 4, use::Acc, 16>& d,
                                    matrix<fpfmt::e8m7, 4, 4, use::A, 16>& a,
                                    matrix<fpfmt::e8m7, 4, 4, use::B, 16>& b,
                                    matrix<fpfmt::e8m23, 4, 4, use::Acc, 16>& c)
        {
            d.data = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(
                std::bit_cast<int16x4>(a.data), std::bit_cast<int16x4>(b.data), c.data, 0, 0, 0);
        }
        __device__ static void wmma(matrix<fpfmt::e8m23, 4, 4, use::Acc, 16>& d,
                                    matrix<fpfmt::e8m10_e8m7x2split, 4, 4, use::A, 16>& a,
                                    matrix<fpfmt::e8m10_e8m7x2split, 4, 4, use::B, 16>& b,
                                    matrix<fpfmt::e8m23, 4, 4, use::Acc, 16>& c)
        {
            d.data =
                __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(std::bit_cast<int16x4>(plane<1>(a).data),
                                                       std::bit_cast<int16x4>(plane<0>(b).data),
                                                       c.data,
                                                       0,
                                                       0,
                                                       0);
            d.data =
                __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(std::bit_cast<int16x4>(plane<0>(a).data),
                                                       std::bit_cast<int16x4>(plane<1>(b).data),
                                                       d.data,
                                                       0,
                                                       0,
                                                       0);
            d.data =
                __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(std::bit_cast<int16x4>(plane<0>(a).data),
                                                       std::bit_cast<int16x4>(plane<0>(b).data),
                                                       d.data,
                                                       0,
                                                       0,
                                                       0);
        }
    };

    // 2:4 structured-sparse MFMA (V_SMFMAC_F32_16X16X64).
    //
    // A is a compressed sparse operand carrying its own sparsity index; B is the
    // dense 64x16 operand; D/C are 16x16. Only n2of4 is accepted, so a 1:4 staging
    // operand has to pass through matrix_cast first.
    struct smma
    {
        __device__ static void wmma(matrix<fpfmt::e8m23, 16, 16, use::Acc>& d,
                                    sparse_matrix<fpfmt::e5m10, 16, 64, use::A, sparsity::n2of4>& a,
                                    matrix<fpfmt::e5m10, 64, 16, use::B>& b,
                                    matrix<fpfmt::e8m23, 16, 16, use::Acc>& c)
        {
            d.data = __builtin_amdgcn_smfmac_f32_16x16x64_f16(
                a.data, b.data, c.data, static_cast<int>(a.idx), 0, 0);
        }
        __device__ static void wmma(matrix<fpfmt::e8m23, 16, 16, use::Acc>& d,
                                    sparse_matrix<fpfmt::e8m7, 16, 64, use::A, sparsity::n2of4>& a,
                                    matrix<fpfmt::e8m7, 64, 16, use::B>& b,
                                    matrix<fpfmt::e8m23, 16, 16, use::Acc>& c)
        {
            d.data = __builtin_amdgcn_smfmac_f32_16x16x64_bf16(
                a.data, b.data, c.data, static_cast<int>(a.idx), 0, 0);
        }
        // TF32 as three bf16 smfmacs, dropping the small*small term. Splitting is per-element, so
        // both halves of A keep the source's sparsity pattern and one `idx` serves all three.
        __device__ static void
        wmma(matrix<fpfmt::e8m23, 16, 16, use::Acc>& d,
             sparse_matrix<fpfmt::e8m10_e8m7x2split, 16, 64, use::A, sparsity::n2of4>& a,
             matrix<fpfmt::e8m10_e8m7x2split, 64, 16, use::B>& b,
             matrix<fpfmt::e8m23, 16, 16, use::Acc>& c)
        {
            const int idx = static_cast<int>(a.idx);

            d.data = __builtin_amdgcn_smfmac_f32_16x16x64_bf16(
                plane<0>(a).data, plane<0>(b).data, c.data, idx, 0, 0);
            d.data = __builtin_amdgcn_smfmac_f32_16x16x64_bf16(
                plane<1>(a).data, plane<0>(b).data, d.data, idx, 0, 0);
            d.data = __builtin_amdgcn_smfmac_f32_16x16x64_bf16(
                plane<0>(a).data, plane<1>(b).data, d.data, idx, 0, 0);
        }
        __device__ static void wmma(matrix<fpfmt::e8m23, 16, 16, use::Acc>& d,
                                    sparse_matrix<fpfmt::e8m10, 16, 64, use::A, sparsity::n2of4>& a,
                                    matrix<fpfmt::e8m10, 64, 16, use::B>& b,
                                    matrix<fpfmt::e8m23, 16, 16, use::Acc>& c)
        {
            sparse_matrix<fpfmt::e8m10_e8m7x2split, 16, 64, use::A, sparsity::n2of4> a_split;
            matrix<fpfmt::e8m10_e8m7x2split, 64, 16, use::B> b_split;
            matrix_cast(a_split, a);
            matrix_cast(b_split, b);
            wmma(d, a_split, b_split, c);
        }
    };

    template <typename T>
    __device__ static auto make_buffer(T* global_ptr, int64_t global_size) -> buffer_t
    {
        constexpr std::int32_t data_format = 1 << 15;
        return __builtin_amdgcn_make_buffer_rsrc(const_cast<std::remove_const_t<T>*>(global_ptr),
                                                 0,
                                                 global_size * sizeof(T),
                                                 data_format);
    }

    // The buffer instructions treat both offsets as unsigned 32-bit values, and a buffer spans up
    // to 4 GiB, so the offsets are unsigned here and every caller computes them modulo 2^32. The
    // builtins take an int: since C++20 the conversion is defined modulo 2^32, so the cast below
    // hands the hardware the same bits under a different name.
    template <int BytesPerLane>
    struct buffer_load_lds
    {
        __device__ static void
        load(buffer_t buffer, void* lds_ptr, uint32_t v_offset, uint32_t s_offset)
        {
            const int v = static_cast<int>(v_offset);
            const int s = static_cast<int>(s_offset);
            if constexpr(BytesPerLane == 16)
            {
                __builtin_amdgcn_raw_ptr_buffer_load_lds(buffer, lds_ptr, 16, v, s, 0, 0);
            }
            else if constexpr(BytesPerLane == 4)
            {
                __builtin_amdgcn_raw_ptr_buffer_load_lds(buffer, lds_ptr, 4, v, s, 0, 0);
            }
            else if constexpr(BytesPerLane == 2)
            {
                __builtin_amdgcn_raw_ptr_buffer_load_lds(buffer, lds_ptr, 2, v, s, 0, 0);
            }
            else
            {
                static_assert(false, "BytesPerLane must be 2, 4, or 16");
            }
        }
    };

    // Issues buffer_load_lds untracked by the compiler's wait-count insertion; the caller's vmcnt
    // waits, or async_mark and s_wait_asyncmark, must cover it before LDS reads of the destination.
    //
    // Unsigned offsets, as in buffer_load_lds.
    template <int BytesPerLane>
    struct buffer_load_async_lds
    {
        static_assert(BytesPerLane == 16, "BytesPerLane must be 16");

        __device__ static void
        load(buffer_t buffer, void* lds_ptr, uint32_t v_offset, uint32_t s_offset)
        {
            const int v = static_cast<int>(v_offset);
            const int s = static_cast<int>(s_offset);
            __builtin_amdgcn_raw_ptr_buffer_load_async_lds(buffer, lds_ptr, 16, v, s, 0, 0);
        }
    };

    // Issues a buffer_load_dword ... lds with EXEC = 0, which writes no LDS and counts in vmcnt.
    //
    // Measured on gfx950. A wave with fewer loads than the others issues it to match their count.
    //
    // The compiler's wait-count insertion does not count it, so the compiler's own vmcnt waits are
    // stricter than needed but never too weak. The asm omits a memory clobber so that the compiler
    // can schedule memory operations across it.
    __device__ static void buffer_load_lds_nothing(buffer_t buffer)
    {
        uint64_t exec;
        asm volatile("s_mov_b64 %0, exec\n\t"
                     "s_mov_b64 exec, 0\n\t"
                     "buffer_load_dword %1, %2, 0 offen lds\n\t"
                     "s_mov_b64 exec, %0"
                     : "=&s"(exec)
                     : "v"(0), "s"(buffer));
    }

    // Aux is the instruction's cache-policy bits (2: nontemporal).
    //
    // Unsigned offsets, as in buffer_load_lds.
    template <int BytesPerLane, int Aux = 0>
    struct buffer_store
    {
        __device__ static void
        store(buffer_t buffer, void* src, uint32_t v_offset, uint32_t s_offset)
        {
            const int v = static_cast<int>(v_offset);
            const int s = static_cast<int>(s_offset);
            if constexpr(BytesPerLane == 16)
            {
                __builtin_amdgcn_raw_buffer_store_b128(
                    *static_cast<uint32x4*>(src), buffer, v, s, Aux);
            }
            else if constexpr(BytesPerLane == 12)
            {
                __builtin_amdgcn_raw_buffer_store_b96(
                    *static_cast<uint32x3*>(src), buffer, v, s, Aux);
            }
            else if constexpr(BytesPerLane == 8)
            {
                __builtin_amdgcn_raw_buffer_store_b64(
                    *static_cast<uint32x2*>(src), buffer, v, s, Aux);
            }
            else if constexpr(BytesPerLane == 4)
            {
                __builtin_amdgcn_raw_buffer_store_b32(
                    *static_cast<uint32_t*>(src), buffer, v, s, Aux);
            }
            else if constexpr(BytesPerLane == 2)
            {
                __builtin_amdgcn_raw_buffer_store_b16(
                    *static_cast<uint16_t*>(src), buffer, v, s, Aux);
            }
            else if constexpr(BytesPerLane == 1)
            {
                __builtin_amdgcn_raw_buffer_store_b8(
                    *static_cast<uint8_t*>(src), buffer, v, s, Aux);
            }
            else
            {
                static_assert(false, "BytesPerLane must be 1, 2, 4, 8, 12, or 16.");
            }
        }
    };

    // Symmetric to buffer_store: a raw buffer (V#) load dispatched on per-lane byte
    // width, writing the result into `dest`.
    //
    // Buffer addressing gives free hardware bounds checking (OOB lanes read 0).
    //
    // Unsigned offsets, as in buffer_load_lds.
    template <int BytesPerLane>
    struct buffer_load
    {
        __device__ static void
        load(buffer_t buffer, void* dest, uint32_t v_offset, uint32_t s_offset)
        {
            const int v = static_cast<int>(v_offset);
            const int s = static_cast<int>(s_offset);
            if constexpr(BytesPerLane == 16)
            {
                *static_cast<uint32x4*>(dest) =
                    __builtin_amdgcn_raw_buffer_load_b128(buffer, v, s, 0);
            }
            else if constexpr(BytesPerLane == 12)
            {
                *static_cast<uint32x3*>(dest) =
                    __builtin_amdgcn_raw_buffer_load_b96(buffer, v, s, 0);
            }
            else if constexpr(BytesPerLane == 8)
            {
                *static_cast<uint32x2*>(dest) =
                    __builtin_amdgcn_raw_buffer_load_b64(buffer, v, s, 0);
            }
            else if constexpr(BytesPerLane == 4)
            {
                *static_cast<uint32_t*>(dest) =
                    __builtin_amdgcn_raw_buffer_load_b32(buffer, v, s, 0);
            }
            else if constexpr(BytesPerLane == 2)
            {
                *static_cast<uint16_t*>(dest) =
                    __builtin_amdgcn_raw_buffer_load_b16(buffer, v, s, 0);
            }
            else if constexpr(BytesPerLane == 1)
            {
                *static_cast<uint8_t*>(dest) = __builtin_amdgcn_raw_buffer_load_b8(buffer, v, s, 0);
            }
            else
            {
                static_assert(false, "BytesPerLane must be 1, 2, 4, 8, 12, or 16.");
            }
        }
    };

    template <int BytesPerLane>
    struct global_or_ds_load
    {
        using type                         = packed_type<BytesPerLane>;
        static constexpr int bits_per_load = BytesPerLane * 8;
        inline __device__ static auto map(int lane, int item, int) -> std::array<int, 2>
        {
            return {lane, item};
        }
        inline __device__ static void load(const void* ptr, void* dest)
        {
            *reinterpret_cast<type*>(dest) = *reinterpret_cast<const type*>(ptr);
        }
    };
    template <int BytesPerLane>
    using ds_load      = global_or_ds_load<BytesPerLane>;
    using ds_load_b32  = ds_load<4>;
    using ds_load_b64  = ds_load<8>;
    using ds_load_b96  = ds_load<12>;
    using ds_load_b128 = ds_load<16>;
    template <int BytesPerLane>
    using global_load      = global_or_ds_load<BytesPerLane>;
    using global_load_b32  = global_load<4>;
    using global_load_b64  = global_load<8>;
    using global_load_b96  = global_load<12>;
    using global_load_b128 = global_load<16>;

    struct ds_read_b64_tr_b16
    {
        using type                         = int16x4;
        static constexpr int bits_per_load = 64;
        inline __device__ __host__ static constexpr auto
        map(int lane, int item, int bits_per_item) -> std::array<int, 2>
        {
            const auto num_items = bits_per_load / bits_per_item;
            const auto item0     = item / num_items * num_items;
            item                 = item % num_items;
            return {lane % 4 * 4 ^ lane / 16 * 16 ^ item, lane / 4 % 4 ^ item0};
        }
        inline __device__ static void load(void* lds_ptr, void* dest)
        {
            *reinterpret_cast<type*>(dest) =
                __builtin_amdgcn_ds_read_tr16_b64_v4i16(reinterpret_cast<type*>(lds_ptr));
        }
    };

    struct ds_read_b64_tr_b8
    {
        using type                         = int32x2;
        static constexpr int bits_per_load = 64;
        inline __device__ static auto
        map(int lane, int item, int bits_per_item) -> std::array<int, 2>
        {
            const auto num_items = bits_per_load / bits_per_item;
            const auto item0     = item / num_items * num_items;
            item                 = item % num_items;
            return {lane % 2 * 8 ^ lane / 16 * 16 ^ item, lane / 2 % 8 ^ item0};
        }
        inline __device__ static void load(void* lds_ptr, void* dest)
        {
            *reinterpret_cast<type*>(dest) =
                __builtin_amdgcn_ds_read_tr8_b64_v2i32(reinterpret_cast<type*>(lds_ptr));
        }
    };

    template <int BytesPerLane>
    struct global_or_ds_store
    {
        using type                          = packed_type<BytesPerLane>;
        static constexpr int bits_per_store = BytesPerLane * 8;
        inline __device__ static auto map(int lane, int item, int) -> std::array<int, 2>
        {
            return {lane, item};
        }
        inline __device__ static void store(void* lds_ptr, void* dest)
        {
            *reinterpret_cast<type*>(lds_ptr) = *reinterpret_cast<type*>(dest);
        }
    };
    template <int BytesPerLane>
    using ds_store      = global_or_ds_store<BytesPerLane>;
    using ds_store_b32  = ds_store<4>;
    using ds_store_b64  = ds_store<8>;
    using ds_store_b96  = ds_store<12>;
    using ds_store_b128 = ds_store<16>;
    template <int BytesPerLane>
    using global_store      = global_or_ds_store<BytesPerLane>;
    using global_store_b32  = global_store<4>;
    using global_store_b64  = global_store<8>;
    using global_store_b96  = global_store<12>;
    using global_store_b128 = global_store<16>;

    static constexpr uint16_t max_vmcnt   = cdna4_info::max_vmcnt;
    static constexpr uint16_t max_lgkmcnt = cdna4_info::max_lgkmcnt;
    static constexpr uint16_t max_expcnt  = cdna4_info::max_expcnt;
    // Pack a waitcnt SIMM16 from separate vm/lgkm/exp counts.
    //
    // SIMM16[3:0] = vmcount low bits, [6:4] = export/mem-write count,
    // [11:8] = LGKMcnt (scalar-mem/GDS/LDS), [15:14] = vmcount high bits.
    inline __device__ static constexpr auto makecnt(uint16_t vmcnt   = max_vmcnt,
                                                    uint16_t lgkmcnt = max_lgkmcnt,
                                                    uint16_t expcnt  = max_expcnt) -> uint16_t
    {
        const uint16_t vmbits   = vmcnt & 0xF | (vmcnt & 0x30) << (14 - 4);
        const uint16_t lgkmbits = (lgkmcnt & 0xF) << 8;
        const uint16_t expbits  = (expcnt & 0x7) << 4;
        return vmbits | lgkmbits | expbits;
    }
    template <uint16_t Cnt>
    __device__ static void s_wait_vmcnt()
    {
        __builtin_amdgcn_s_waitcnt(makecnt(Cnt));
    }
    template <uint16_t Cnt>
    __device__ static void s_wait_lgkmcnt()
    {
        __builtin_amdgcn_s_waitcnt(makecnt(max_vmcnt, Cnt));
    }
    template <uint16_t Cnt>
    __device__ static void s_wait_expcnt()
    {
        __builtin_amdgcn_s_waitcnt(makecnt(max_vmcnt, max_lgkmcnt, Cnt));
    }
    // Closes the group of asynchronous loads issued since the previous async_mark.
    // With HIPCONV_ASYNCMARK_STAGES, stage mask 0 names every stage, so all loads share one
    // sequence as with the original signature.
    __device__ static void async_mark()
    {
#ifdef HIPCONV_ASYNCMARK_STAGES
        __builtin_amdgcn_asyncmark(0);
#else
        __builtin_amdgcn_asyncmark();
#endif
    }
    // Waits until at most N groups of asynchronous loads are outstanding.
    // The compiler derives the vmcnt from the instructions issued since each async_mark.
    template <int N>
    __device__ static void s_wait_asyncmark()
    {
#ifdef HIPCONV_ASYNCMARK_STAGES
        __builtin_amdgcn_wait_asyncmark(N, 0);
#else
        __builtin_amdgcn_wait_asyncmark(N);
#endif
    }
};

} // namespace bunnies
