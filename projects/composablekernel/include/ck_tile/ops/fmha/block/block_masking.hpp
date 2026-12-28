// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"

#include <cstdint>

namespace ck_tile {

// A split count with the magic numbers of the division by it, for kernels whose host has
// them: on the device a division by the plain count is a run-time one.
struct SplitCountMdiv
{
    index_t value;
    mdiv2 mdiv;

    CK_TILE_HOST_DEVICE constexpr operator index_t() const { return value; }
};

namespace detail {
// ceil(n / num_splits) of a non-negative n
CK_TILE_HOST_DEVICE constexpr index_t split_divide_ceil(index_t n, index_t num_splits)
{
    return integer_divide_ceil(n, num_splits);
}
CK_TILE_HOST_DEVICE index_t split_divide_ceil(index_t n, const SplitCountMdiv& num_splits)
{
    return static_cast<index_t>(
        num_splits.mdiv.div(static_cast<uint32_t>(n + num_splits.value - 1)));
}
} // namespace detail

enum struct GenericAttentionMaskEnum
{
    NO_MASK = 0,

    // below enum could be causal, or sliding window
    MASK_FROM_TOP_LEFT     = 1,
    MASK_FROM_BOTTOM_RIGHT = 2,

    // this enum maybe not used by xformer/FA, since it's hard to
    // specify left/right window for varlen case. put it here for
    // debug purpose
    MASK_GENERIC,
};

// clang-format off
/*  generic Attention Mask Coordinate
    use x(horizontal axis), y(vertical axis) to describe mask.
    top-left corner is origin

    x=1/y=5(top-left)  x=4/y=5(botm-r)    x=6/y=5            x=8/y=5(no mask)
    1 * * * * * * *    1 1 1 1 * * * *    1 1 1 1 1 1 * *    1 1 1 1 1 1 1 1
    1 1 * * * * * *    1 1 1 1 1 * * *    1 1 1 1 1 1 1 *    1 1 1 1 1 1 1 1
    1 1 1 * * * * *    1 1 1 1 1 1 * *    1 1 1 1 1 1 1 1    1 1 1 1 1 1 1 1
    1 1 1 1 * * * *    1 1 1 1 1 1 1 *    1 1 1 1 1 1 1 1    1 1 1 1 1 1 1 1
    1 1 1 1 1 * * *    1 1 1 1 1 1 1 1    1 1 1 1 1 1 1 1    1 1 1 1 1 1 1 1
    l=7,-1/r=0(tl)     l=7,-1/r=0(br)

    x=1/y=2            x=4/y=2            x=6/y=2            x=8/y=2
    1 * * * * * * *    1 1 1 1 * * * *    1 1 1 1 1 1 * *    1 1 1 1 1 1 1 1
    1 1 * * * * * *    1 1 1 1 1 * * *    1 1 1 1 1 1 1 *    1 1 1 1 1 1 1 1
    * 1 1 * * * * *    * 1 1 1 1 1 * *    * 1 1 1 1 1 1 1    * 1 1 1 1 1 1 1
    * * 1 1 * * * *    * * 1 1 1 1 1 *    * * 1 1 1 1 1 1    * * 1 1 1 1 1 1
    * * * 1 1 * * *    * * * 1 1 1 1 1    * * * 1 1 1 1 1    * * * 1 1 1 1 1
    l=1/r=0(tl)        l=1/r=3(tl)        l=1/r=5(tl)        l=1/r=7(tl)
                       l=4/r=0(br)        l=4/r=2(br)        l=4/r=4(br)

                       x=4/y=-1           x=6/y=-1            x=8/y=-1
                       * * 1 1 * * * *    * * 1 1 1 1 * *    * * 1 1 1 1 1 1
                       * * * 1 1 * * *    * * * 1 1 1 1 *    * * * 1 1 1 1 1
                       * * * * 1 1 * *    * * * * 1 1 1 1    * * * * 1 1 1 1
                       * * * * * 1 1 *    * * * * * 1 1 1    * * * * * 1 1 1
                       * * * * * * 1 1    * * * * * * 1 1    * * * * * * 1 1

    x=-2/y=5           x=1/y=5(top-left)  x=0/y=5(botm-r)
    * * * * * * * *    1 * * *            * * * *
    * * * * * * * *    1 1 * *            1 * * *
    * * * * * * * *    1 1 1 *            1 1 * *
    1 * * * * * * *    1 1 1 1            1 1 1 *
    1 1 * * * * * *    1 1 1 1            1 1 1 1

    Validations:
        x + y > 1 (x + y >= 2)

    Note:
        y = seq_q, x = 1 -> top-left
        y = seq_q, x = seq_k - seq_q + 1 -> bottom-right
        y < seq_q, x < seq_k -> local-attn
        y = seq_q, x = seq_k -> no mask

*/
namespace impl {
    template <bool IsMasking_, bool IsLocal_> struct MaskName;
    template<> struct MaskName<false, false> { static constexpr const char * name = "mn"; };
    template<> struct MaskName<false, true> { static constexpr const char * name = "mn"; };
    template<> struct MaskName<true, false> { static constexpr const char * name = "mc"; };
    template<> struct MaskName<true, true> { static constexpr const char * name = "mg"; };
}
// clang-format on

template <bool IsMasking_ = true, bool IsLocal_ = false>
struct GenericAttentionMask
{
    static constexpr bool IsMasking = IsMasking_; // false will disable masking
    static constexpr bool IsLocal   = IsLocal_;   // if true, upper/lower area could have mask,
                                                  // else only upper-right could have mask

    static constexpr const char* name = impl::MaskName<IsMasking, IsLocal>::name;

    CK_TILE_HOST_DEVICE GenericAttentionMask(index_t y_total_, index_t x_total_)
        : GenericAttentionMask(0, 0, 0, y_total_, x_total_)
    {
    }

    CK_TILE_HOST_DEVICE
    GenericAttentionMask(index_t y_, index_t x_, index_t sink_, index_t y_total_, index_t x_total_)
        : y(y_), x(x_), sink(sink_), y_total(y_total_), x_total(x_total_)
    {
    }
    template <typename MaskCoordinates>
    CK_TILE_HOST_DEVICE GenericAttentionMask(const MaskCoordinates& mask_coord)
        : y(mask_coord.at(number<0>{})),
          x(mask_coord.at(number<1>{})),
          sink(mask_coord.at(number<2>{})),
          y_total(mask_coord.at(number<3>{})),
          x_total(mask_coord.at(number<4>{}))
    {
    }

    // to get the loop length along X axis, return index:[start, end), end-start=length
    // use this if need loop over X axis tile by tile (like k-seqlen loopover)
    // TODO: x_end still could be negative, so end-start could be negative(need check)
    template <index_t XTile>
    CK_TILE_HOST_DEVICE constexpr auto
    GetTileRangeAlongX(index_t i_y, index_t y_tile, number<XTile>) const
    {
        if constexpr(!IsMasking)
            return ck_tile::make_tuple(0, x_total);
        constexpr long_index_t kMaxIdx = static_cast<long_index_t>(numeric<index_t>::max());
        index_t x_start                = [&]() {
            if constexpr(IsLocal)
            {
                const long_index_t raw_start =
                    max(static_cast<long_index_t>(i_y) - y + 1, long_index_t{0});
                return static_cast<index_t>(min((raw_start / XTile) * XTile, kMaxIdx));
            }
            else
                return 0;
        }();
        const long_index_t raw_end = min(static_cast<long_index_t>(i_y) + y_tile - 1 + x,
                                         static_cast<long_index_t>(x_total));
        const index_t x_end =
            raw_end <= 0
                ? index_t{0}
                : static_cast<index_t>(min(((raw_end + XTile - 1) / XTile) * XTile, kMaxIdx));
        return ck_tile::make_tuple(x_start, x_end);
    }

    template <index_t YTile, index_t XTile>
    CK_TILE_HOST_DEVICE constexpr auto
    GetTileRangeAlongX(index_t i_y, number<YTile>, number<XTile> x_tile) const
    {
        return GetTileRangeAlongX(i_y, index_t{YTile}, x_tile);
    }

    template <index_t XTile>
    CK_TILE_HOST_DEVICE constexpr auto
    GetSinkTileRangeAlongX(index_t i_y, index_t y_tile, number<XTile>) const
    {
        if constexpr(!IsMasking)
            return ck_tile::make_tuple(0, 0, x_total);
        constexpr long_index_t kMaxIdx = static_cast<long_index_t>(numeric<index_t>::max());
        index_t x_start                = [&]() {
            if constexpr(IsLocal)
            {
                const long_index_t raw_start =
                    max(static_cast<long_index_t>(i_y) - y + 1, long_index_t{0});
                return static_cast<index_t>(min((raw_start / XTile) * XTile, kMaxIdx));
            }
            else
                return 0;
        }();
        const long_index_t raw_end = min(static_cast<long_index_t>(i_y) + y_tile - 1 + x,
                                         static_cast<long_index_t>(x_total));
        const index_t x_end =
            raw_end <= 0
                ? index_t{0}
                : static_cast<index_t>(min(((raw_end + XTile - 1) / XTile) * XTile, kMaxIdx));
        const index_t sink_seq_end =
            sink > 0
                ? static_cast<index_t>(
                      min(((static_cast<long_index_t>(sink) + XTile - 1) / XTile) * XTile, kMaxIdx))
                : 0;
        if(x_start <= sink_seq_end && sink > 0)
            return ck_tile::make_tuple(0, 0, x_end);
        return ck_tile::make_tuple(sink_seq_end, x_start, x_end);
    }

    template <index_t YTile, index_t XTile>
    CK_TILE_HOST_DEVICE constexpr auto
    GetSinkTileRangeAlongX(index_t i_y, number<YTile>, number<XTile> x_tile) const
    {
        return GetSinkTileRangeAlongX(i_y, index_t{YTile}, x_tile);
    }

    // to get the loop length along Y axis, return index:[start, end), end-start=length
    // use this if need loop over Y axis tile by tile (like q-seqlen loopover)
    // TODO: y_end still could be negative, so end-start could be negative(need check)
    template <index_t YTile, index_t XTile>
    CK_TILE_HOST_DEVICE constexpr auto
    GetTileRangeAlongY(index_t i_x, number<YTile>, number<XTile>) const
    {
        if constexpr(!IsMasking)
        {
            return ck_tile::make_tuple(0, y_total);
        }
        else
        {
            constexpr long_index_t kMaxIdx = static_cast<long_index_t>(numeric<index_t>::max());
            constexpr long_index_t y_tile  = YTile;
            constexpr long_index_t x_tile  = XTile;
            const long_index_t raw_start =
                -static_cast<long_index_t>(x) + static_cast<long_index_t>(i_x) + 1;
            const long_index_t raw_end =
                static_cast<long_index_t>(i_x) + x_tile - 1 + static_cast<long_index_t>(y);
            const long_index_t clamped_end =
                IsLocal ? ck_tile::min(raw_end, static_cast<long_index_t>(y_total))
                        : static_cast<long_index_t>(y_total);
            if(clamped_end <= 0 || raw_start >= clamped_end)
                return ck_tile::make_tuple(index_t{0}, index_t{0});
            const index_t y_start = static_cast<index_t>(ck_tile::min(
                (ck_tile::max(raw_start, long_index_t{0}) / y_tile) * y_tile, kMaxIdx));
            const index_t y_end   = static_cast<index_t>(
                ck_tile::min(((clamped_end + y_tile - 1) / y_tile) * y_tile, kMaxIdx));
            return ck_tile::make_tuple(y_start, y_end);
        }
    }

    // per-pixel check if out-of-bound, if true, need mask a value(like -INF)
    CK_TILE_HOST_DEVICE constexpr auto IsOutOfBound(index_t i_y, index_t i_x) const
    {
        if constexpr(!IsMasking)
        {
            return i_x >= x_total;
        }
        else
        {
            // no need to do min/max here, since i_x will never be < 0 or >= x_total
#if defined(__HIP_DEVICE_COMPILE__)
            const index_t x_start = (index_t{1} - y) + i_y;
            const index_t x_end   = min(i_y + min(x, x_total), x_total);
#else
            const long_index_t x_start = static_cast<long_index_t>(i_y) - y + 1;
            const long_index_t x_end =
                min(static_cast<long_index_t>(i_y) + x, static_cast<long_index_t>(x_total));
#endif

            if constexpr(IsLocal)
            {
                return i_x < x_start || i_x >= x_end;
            }
            else
            {
                return i_x >= x_end || i_y >= y_total;
            }
        }
    }

    CK_TILE_HOST_DEVICE constexpr auto IsOutOfSinkBound(index_t i_y, index_t i_x) const
    {
        if constexpr(!IsMasking)
            return i_x >= x_total;
            // no need to do min/max here, since i_x will never be < 0 or >= x_total
#if defined(__HIP_DEVICE_COMPILE__)
        const index_t x_start = (index_t{1} - y) + i_y;
        const index_t x_end   = min(i_y + min(x, x_total), x_total);
#else
        const long_index_t x_start = static_cast<long_index_t>(i_y) - y + 1;
        const long_index_t x_end =
            min(static_cast<long_index_t>(i_y) + x, static_cast<long_index_t>(x_total));
#endif

        // Sink un-mask predicate, clause by clause:
        //   i_x < sink       : the column lives inside the StreamLLM sink prefix.
        //   i_x < x_end      : the column is within the valid key range and not in
        //                      the masked-out future of the window (min(i_y + x, x_total));
        //                      without this, queries <= sink-1 would be allowed to look at
        //                      later sink positions under causality / right-window, or at
        //                      padded columns >= x_total when sink > x_total.
        //   y < y_total      : the local window doesn't already span everything
        //                      (otherwise sink un-mask is meaningless).
        //   i_y < x_total    : the query row is in-range vs. the key sequence
        //                      (handles seqlen_q > seqlen_k padding).
#if defined(__gfx1250__)
        // Branch-free: short-circuiting these divergent clauses emits an exec-mask
        // save/branch/restore each. gfx1250 only -- on wave64 the extra live masks
        // are SGPR pairs and overflow the file. bool locals keep the deduced return
        // type bool, since bool & bool yields int.
        const bool in_sink = (i_x < sink) & (i_x < x_end) & (y < y_total) & (i_y < x_total);
        if constexpr(IsLocal)
        {
            const bool out = (!in_sink) & ((i_x < x_start) | (i_x >= x_end));
            return out;
        }
        else
        {
            const bool out = (!in_sink) & ((i_x >= x_end) | (i_y >= y_total));
            return out;
        }
#else
        if((i_x < sink) && (i_x < x_end) && (y < y_total) && i_y < x_total)
            return false;
        else if constexpr(IsLocal)
            return i_x < x_start || i_x >= x_end;
        else
            return i_x >= x_end || i_y >= y_total;
#endif
    }

    // if current tile is at the edge, means need per-pixel mask check.
    // otherwise no need to check per-pixel
    // Attention! assume the idex passed in this function is with in range of GetTileRangeAlongX/Y()
    // can be used as a fast-path to decide if do per-pixel check or not
    template <index_t TileHeight, index_t TileWidth>
    CK_TILE_HOST_DEVICE constexpr auto
    IsEdgeTile(index_t i_tile_top, index_t i_tile_left, number<TileHeight>, number<TileWidth>) const
    {
        if constexpr(!IsMasking)
        {
            // TODO: no need to check begin
            return (static_cast<long_index_t>(i_tile_left) + TileWidth) > x_total;
        }
        else
        {
            if constexpr(IsLocal)
            {
                // check top-right corner > x or left-borrom corner < x
                const long_index_t i_tile_right =
                    static_cast<long_index_t>(i_tile_left) + TileWidth;
                const long_index_t i_tile_bottom =
                    static_cast<long_index_t>(i_tile_top) + TileHeight;
                const long_index_t top_plus_x = static_cast<long_index_t>(i_tile_top) + x;
                const long_index_t x_end      = min(top_plus_x, static_cast<long_index_t>(x_total));

                bool top_right_edge = i_tile_right > top_plus_x;
                bool bottom_left_edge =
                    i_tile_bottom > (static_cast<long_index_t>(i_tile_left) + y);
                bool is_partial_out_of_bound =
                    i_tile_right > x_end; // only consider right-pad for now

                return top_right_edge || bottom_left_edge || is_partial_out_of_bound;
            }
            else
            {
                // only need to check top-right corner > x
                const long_index_t i_tile_right =
                    static_cast<long_index_t>(i_tile_left) + TileWidth;
                const long_index_t x_end = min(static_cast<long_index_t>(i_tile_top) + x,
                                               static_cast<long_index_t>(x_total));

                bool top_right_edge = i_tile_right > x_end;
                return top_right_edge;
            }
        }
    }

    // Same contract as SimplifiedGenericAttentionMask::IsEdgeTileForValidRows. This mask keeps the
    // conservative IsEdgeTile answer: without a local window it never tests the bottom edge, and
    // the local-window form is not narrowed to the valid rows.
    template <index_t TileWidth>
    CK_TILE_HOST_DEVICE constexpr auto IsEdgeTileForValidRows(index_t i_tile_top,
                                                              index_t i_tile_left,
                                                              index_t tile_height,
                                                              number<TileWidth>) const
    {
        if constexpr(!IsMasking)
            return (static_cast<long_index_t>(i_tile_left) + TileWidth) > x_total;
        const long_index_t i_tile_right = static_cast<long_index_t>(i_tile_left) + TileWidth;
        const long_index_t x_end =
            min(static_cast<long_index_t>(i_tile_top) + x, static_cast<long_index_t>(x_total));
        if constexpr(IsLocal)
        {
            const long_index_t i_tile_bottom = static_cast<long_index_t>(i_tile_top) + tile_height;
            return (i_tile_right > x_end) ||
                   (i_tile_bottom > (static_cast<long_index_t>(i_tile_left) + y));
        }
        else
        {
            return i_tile_right > x_end;
        }
    }

    // The valid non-negative key columns of row i_y as (x_start, width): for i_x >= 0,
    // uint32_t(i_x) - uint32_t(x_start) >= width matches IsOutOfBound(i_y, i_x).
    CK_TILE_HOST_DEVICE constexpr auto GetRowRangeUnsigned(index_t i_y) const
    {
        static_assert(IsMasking);
        const index_t x_end = min(i_y + min(x, x_total), x_total);
        if constexpr(IsLocal)
        {
            const index_t x_start = (index_t{1} - y) + i_y;
            const uint32_t width  = x_start < x_end ? uint32_t(x_end) - uint32_t(x_start) : 0u;
            return ck_tile::make_tuple(x_start, width);
        }
        else
        {
            const uint32_t width = i_y < y_total && x_end > 0 ? uint32_t(x_end) : 0u;
            return ck_tile::make_tuple(index_t{0}, width);
        }
    }

    template <index_t TileHeight, index_t TileWidth>
    CK_TILE_HOST_DEVICE constexpr auto IsEdgeTileForValidRows(index_t i_tile_top,
                                                              index_t i_tile_left,
                                                              number<TileHeight> h,
                                                              number<TileWidth> w) const
    {
        return IsEdgeTile(i_tile_top, i_tile_left, h, w);
    }

    // the key sequence length, i.e. one past the last valid X index
    CK_TILE_HOST_DEVICE constexpr index_t GetXTotal() const { return x_total; }
    // the query sequence length, i.e. one past the last valid Y index
    CK_TILE_HOST_DEVICE constexpr index_t GetYTotal() const { return y_total; }
    // in-window elements satisfy -y < i_x - i_y < x
    CK_TILE_HOST_DEVICE constexpr index_t GetWindowY() const { return y; }
    CK_TILE_HOST_DEVICE constexpr index_t GetWindowX() const { return x; }
    CK_TILE_HOST_DEVICE constexpr index_t GetSink() const { return sink; }

    private:
    index_t y, x, sink;
    index_t y_total, x_total;
};

// clang-format off
namespace impl {
    template <bool IsMasking_> struct SimplifiedMaskName;
    template<> struct SimplifiedMaskName<false> { static constexpr const char * name = "nomask"; };
    template<> struct SimplifiedMaskName<true> { static constexpr const char * name = "mask"; };
}
// clang-format on

// this version only have 2 variation: masking and non-masking
// This is more friendly to codegen (e.g. need generate less kernel)
// ... with the trade-off that may have more instruction in causal mode
template <bool IsMasking_ = true>
struct SimplifiedGenericAttentionMask
{
    static constexpr bool IsMasking = IsMasking_; // false will disable masking

    static constexpr const char* name = impl::SimplifiedMaskName<IsMasking>::name;

    CK_TILE_HOST_DEVICE SimplifiedGenericAttentionMask(index_t y_total_, index_t x_total_)
        : SimplifiedGenericAttentionMask(0, 0, 0, y_total_, x_total_)
    {
    }

    CK_TILE_HOST_DEVICE
    SimplifiedGenericAttentionMask(
        index_t y_, index_t x_, index_t sink_, index_t y_total_, index_t x_total_)
        : y(y_), x(x_), sink(sink_), y_total(y_total_), x_total(x_total_)
    {
    }
    template <typename MaskCoordinates>
    CK_TILE_HOST_DEVICE SimplifiedGenericAttentionMask(const MaskCoordinates& mask_coord)
        : y(mask_coord.at(number<0>{})),
          x(mask_coord.at(number<1>{})),
          sink(mask_coord.at(number<2>{})),
          y_total(mask_coord.at(number<3>{})),
          x_total(mask_coord.at(number<4>{}))
    {
    }

    // to get the loop length along X axis, return index:[start, end), end-start=length
    // use this if need loop over X axis tile by tile (like k-seqlen loopover)
    // TODO: x_end still could be negative, so end-start could be negative(need check)
    template <index_t XTile>
    CK_TILE_HOST_DEVICE constexpr auto
    GetTileRangeAlongX(index_t i_y, index_t y_tile, number<XTile>) const
    {
        if constexpr(!IsMasking)
            return ck_tile::make_tuple(0, x_total);
        constexpr long_index_t kMaxIdx = static_cast<long_index_t>(numeric<index_t>::max());
        const long_index_t raw_start = max(static_cast<long_index_t>(i_y) - y + 1, long_index_t{0});
        const long_index_t raw_end   = min(static_cast<long_index_t>(i_y) + y_tile - 1 + x,
                                         static_cast<long_index_t>(x_total));
        const index_t x_start = static_cast<index_t>(min((raw_start / XTile) * XTile, kMaxIdx));
        const index_t x_end =
            raw_end <= 0
                ? index_t{0}
                : static_cast<index_t>(min(((raw_end + XTile - 1) / XTile) * XTile, kMaxIdx));
        return ck_tile::make_tuple(x_start, x_end);
    }

    template <index_t YTile, index_t XTile>
    CK_TILE_HOST_DEVICE constexpr auto
    GetTileRangeAlongX(index_t i_y, number<YTile>, number<XTile> x_tile) const
    {
        return GetTileRangeAlongX(i_y, index_t{YTile}, x_tile);
    }

    template <index_t XTile>
    CK_TILE_HOST_DEVICE constexpr auto
    GetSinkTileRangeAlongX(index_t i_y, index_t y_tile, number<XTile>) const
    {
        if constexpr(!IsMasking)
            return ck_tile::make_tuple(0, 0, x_total);
        constexpr long_index_t kMaxIdx = static_cast<long_index_t>(numeric<index_t>::max());
        const long_index_t raw_start = max(static_cast<long_index_t>(i_y) - y + 1, long_index_t{0});
        const long_index_t raw_end   = min(static_cast<long_index_t>(i_y) + y_tile - 1 + x,
                                         static_cast<long_index_t>(x_total));
        const index_t x_start = static_cast<index_t>(min((raw_start / XTile) * XTile, kMaxIdx));
        const index_t x_end =
            raw_end <= 0
                ? index_t{0}
                : static_cast<index_t>(min(((raw_end + XTile - 1) / XTile) * XTile, kMaxIdx));
        const index_t sink_seq_end =
            sink > 0
                ? static_cast<index_t>(
                      min(((static_cast<long_index_t>(sink) + XTile - 1) / XTile) * XTile, kMaxIdx))
                : 0;
        if(x_start <= sink_seq_end && sink > 0)
            return ck_tile::make_tuple(0, 0, x_end);
        return ck_tile::make_tuple(sink_seq_end, x_start, x_end);
    }

    template <index_t YTile, index_t XTile>
    CK_TILE_HOST_DEVICE constexpr auto
    GetSinkTileRangeAlongX(index_t i_y, number<YTile>, number<XTile> x_tile) const
    {
        return GetSinkTileRangeAlongX(i_y, index_t{YTile}, x_tile);
    }

    template <index_t TileHeight, index_t TileWidth>
    CK_TILE_HOST_DEVICE constexpr auto GetTileRangeAlongX(index_t i_y,
                                                          number<TileHeight> height,
                                                          number<TileWidth> width,
                                                          index_t num_splits,
                                                          index_t i_split) const
    {
        auto [origin_start, origin_end] = GetTileRangeAlongX(i_y, height, width);

        const long_index_t x_per_split =
            ck_tile::max(long_index_t{1},
                         integer_divide_ceil(static_cast<long_index_t>(x_total),
                                             static_cast<long_index_t>(num_splits)));
        const long_index_t split_start_64 = x_per_split * static_cast<long_index_t>(i_split);
        const index_t split_start =
            static_cast<index_t>(ck_tile::min(static_cast<long_index_t>(x_total), split_start_64));
        const index_t split_end = static_cast<index_t>(
            ck_tile::min(static_cast<long_index_t>(x_total), split_start_64 + x_per_split));

        return ck_tile::make_tuple(ck_tile::max(origin_start, split_start),
                                   ck_tile::min(origin_end, split_end));
    }

    // Like the overload above, but divides only the tiles inside the mask range among the splits.
    // NumSplits: index_t or SplitCountMdiv.
    template <index_t TileHeight, index_t TileWidth, typename NumSplits>
    CK_TILE_HOST_DEVICE constexpr auto GetSplitTileRangeAlongX(index_t i_y,
                                                               number<TileHeight> height,
                                                               number<TileWidth> width,
                                                               const NumSplits& num_splits,
                                                               index_t i_split) const
    {
        auto [origin_start, origin_end] = GetTileRangeAlongX(i_y, height, width);
        return SplitTileRange(origin_start, origin_end, width, num_splits, i_split);
    }

    // GetSplitTileRangeAlongX for GetSinkTileRangeAlongX: the sink tiles go to split 0.
    template <index_t TileHeight, index_t TileWidth>
    CK_TILE_HOST_DEVICE constexpr auto GetSplitSinkTileRangeAlongX(index_t i_y,
                                                                   number<TileHeight> height,
                                                                   number<TileWidth> width,
                                                                   index_t num_splits,
                                                                   index_t i_split) const
    {
        auto [sink_seq_end, origin_start, origin_end] = GetSinkTileRangeAlongX(i_y, height, width);
        auto [start, end] = SplitTileRange(origin_start, origin_end, width, num_splits, i_split);
        return ck_tile::make_tuple(i_split == 0 ? sink_seq_end : 0, start, end);
    }

    template <index_t TileHeight, index_t TileWidth>
    CK_TILE_HOST_DEVICE constexpr auto GetSinkTileRangeAlongX(index_t i_y,
                                                              number<TileHeight> height,
                                                              number<TileWidth> width,
                                                              index_t num_splits,
                                                              index_t i_split) const
    {
        constexpr long_index_t kMaxIdx  = static_cast<long_index_t>(numeric<index_t>::max());
        constexpr long_index_t w        = TileWidth;
        auto [origin_start, origin_end] = GetTileRangeAlongX(i_y, height, width);
        const long_index_t x_per_split =
            ck_tile::max(long_index_t{1},
                         integer_divide_ceil(static_cast<long_index_t>(x_total),
                                             static_cast<long_index_t>(num_splits)));
        const long_index_t split_start_64 = x_per_split * static_cast<long_index_t>(i_split);
        const index_t split_start =
            static_cast<index_t>(ck_tile::min(static_cast<long_index_t>(x_total), split_start_64));
        const index_t split_end = static_cast<index_t>(
            ck_tile::min(static_cast<long_index_t>(x_total), split_start_64 + x_per_split));
        const index_t sink_seq_end =
            sink > 0 ? static_cast<index_t>(ck_tile::min(
                           ((static_cast<long_index_t>(sink) + w - 1) / w) * w, kMaxIdx))
                     : 0;
        const index_t start = ck_tile::max(origin_start, split_start);
        const index_t end   = ck_tile::min(origin_end, split_end);
        const bool is_first_intersecting_split =
            (split_start <= origin_start && split_end >= origin_start);
        const bool sink_in_range = (sink_seq_end <= start);

        const index_t sink_offset =
            (is_first_intersecting_split && sink_in_range) ? sink_seq_end : 0;
        return ck_tile::make_tuple(sink_offset, start, end);
    }

    // to get the loop length along Y axis, return index:[start, end), end-start=length
    // use this if need loop over Y axis tile by tile (like q-seqlen loopover)
    // TODO: y_end still could be negative, so end-start could be negative(need check)
    template <index_t YTile, index_t XTile>
    CK_TILE_HOST_DEVICE constexpr auto
    GetTileRangeAlongY(index_t i_x, number<YTile>, number<XTile>) const
    {
        if constexpr(!IsMasking)
        {
            return ck_tile::make_tuple(0, y_total);
        }
        else
        {
            constexpr long_index_t kMaxIdx = static_cast<long_index_t>(numeric<index_t>::max());
            constexpr long_index_t y_tile  = YTile;
            constexpr long_index_t x_tile  = XTile;
            const long_index_t raw_start =
                -static_cast<long_index_t>(x) + static_cast<long_index_t>(i_x) + 1;
            const long_index_t raw_end =
                static_cast<long_index_t>(i_x) + x_tile - 1 + static_cast<long_index_t>(y);
            const long_index_t clamped_end =
                ck_tile::min(raw_end, static_cast<long_index_t>(y_total));
            if(clamped_end <= 0 || raw_start >= clamped_end)
                return ck_tile::make_tuple(index_t{0}, index_t{0});
            const index_t y_start = static_cast<index_t>(ck_tile::min(
                (ck_tile::max(raw_start, long_index_t{0}) / y_tile) * y_tile, kMaxIdx));
            const index_t y_end   = static_cast<index_t>(
                ck_tile::min(((clamped_end + y_tile - 1) / y_tile) * y_tile, kMaxIdx));
            return ck_tile::make_tuple(y_start, y_end);
        }
    }

    // per-pixel check if out-of-bound, if true, need mask a value(like -INF)
    CK_TILE_HOST_DEVICE constexpr auto IsOutOfBound(index_t i_y, index_t i_x) const
    {
        if constexpr(!IsMasking)
        {
            // the only case that need do following compare is under kPadSeqLenK
            // ... for non-masking kernel.
            return i_x >= x_total;
        }
        else
        {
#if defined(__HIP_DEVICE_COMPILE__)
            // Keep per-element device masking in 32-bit arithmetic across all architectures,
            // matching GenericAttentionMask::IsOutOfBound while avoiding signed overflow when
            // x approaches INT32_MAX.
            const index_t x_start = (index_t{1} - y) + i_y;
            const index_t x_end   = min(i_y + min(x, x_total), x_total);
#else
            const long_index_t x_start = static_cast<long_index_t>(i_y) - y + 1;
            const long_index_t x_end =
                min(static_cast<long_index_t>(i_y) + x, static_cast<long_index_t>(x_total));
#endif
            return i_x < x_start || i_x >= x_end || i_y >= y_total;
        }
    }

    // A nonempty signed interval has the same membership under unsigned offsets.
    CK_TILE_DEVICE bool IsOutOfBoundUnsigned(index_t i_y, index_t i_x) const
    {
        if constexpr(!IsMasking)
        {
            return IsOutOfBound(i_y, i_x);
        }
        else
        {
            const index_t x_start = (index_t{1} - y) + i_y;
            const index_t x_end   = min(i_y + min(x, x_total), x_total);
            uint32_t width =
                i_y < y_total && x_start < x_end ? uint32_t(x_end) - uint32_t(x_start) : 0u;
            // Blocks folding `d >= (c ? w : 0)` into `!c | (d >= w)`, a per-element SALU OR.
            // Not volatile, so it stays row-invariant.
            asm("" : "+v"(width));
            return uint32_t(i_x) - uint32_t(x_start) >= width;
        }
    }

    // The valid key columns of row i_y as (x_start, width): IsOutOfBoundUnsigned(i_y, i_x) is
    // uint32_t(i_x - x_start) >= width. Lets a caller form the row's bounds once for all its
    // columns.
    CK_TILE_HOST_DEVICE constexpr auto GetRowRangeUnsigned(index_t i_y) const
    {
        static_assert(IsMasking);
        const index_t x_start = (index_t{1} - y) + i_y;
        const index_t x_end   = min(i_y + min(x, x_total), x_total);
        const uint32_t width =
            i_y < y_total && x_start < x_end ? uint32_t(x_end) - uint32_t(x_start) : 0u;
        return ck_tile::make_tuple(x_start, width);
    }

    // IsOutOfBoundUnsigned for rows that are written out (i_y < y_total); for rows at or past
    // y_total the answer is unspecified. Without the row test the width is plain arithmetic, so
    // per element only the subtract, the unsigned compare and the select remain, all in VALU,
    // instead of lane masks ORed in SALU (each OR waits on the VALU compare it reads).
    CK_TILE_HOST_DEVICE constexpr bool IsOutOfBoundUnsignedStoredRow(index_t i_y, index_t i_x) const
    {
        if constexpr(!IsMasking)
        {
            return IsOutOfBound(i_y, i_x);
        }
        else
        {
            // Keep (1 - y) and min(x, x_total) wave-uniform in SGPRs while preventing signed
            // 32-bit overflow when right_size / x approaches INT32_MAX on stored rows (i_y >= 0).
            const index_t x_start = (index_t{1} - y) + i_y;
            const index_t x_end   = min(i_y + min(x, x_total), x_total);
            const uint32_t width =
                x_start < x_end ? uint32_t(x_end) - uint32_t(x_start) : uint32_t{0};
            return uint32_t(i_x) - uint32_t(x_start) >= width;
        }
    }

    // Variant of IsOutOfBoundUnsignedStoredRow for non-negative key columns (i_x >= 0, satisfied
    // by every FMHA tile loop) on stored rows (0 <= i_y < y_total). Clamping x_start >= 0 bounds
    // x_end - x_start within [-INT32_MAX, INT32_MAX] (zero signed 32-bit overflow) while avoiding
    // a per-element ternary select so D64 M128/M256 masked page tiles stay <= 336 VGPRs (Occ=3).
    CK_TILE_HOST_DEVICE constexpr bool IsOutOfBoundUnsignedStoredRowNonNegKey(index_t i_y,
                                                                              index_t i_x) const
    {
        if constexpr(!IsMasking)
        {
            return IsOutOfBound(i_y, i_x);
        }
        else
        {
            const index_t x_start = max(-y + i_y + 1, index_t{0});
            const index_t x_end   = min(i_y + min(x, x_total), x_total);
            const uint32_t width  = uint32_t(max(x_end - x_start, index_t{0}));
            return uint32_t(i_x) - uint32_t(x_start) >= width;
        }
    }

    CK_TILE_HOST_DEVICE constexpr auto IsOutOfSinkBound(index_t i_y, index_t i_x) const
    {
        if constexpr(!IsMasking)
            return i_x >= x_total;
        const index_t x_start = (index_t{1} - y) + i_y;
        const index_t x_end   = min(i_y + min(x, x_total), x_total);
        // See the local-mask IsOutOfSinkBound for the clauses and the gate.
#if defined(__gfx1250__)
        const bool in_sink = (i_x < sink) & (i_x < x_end) & (y < y_total) & (i_y < x_total);
        const bool out     = (!in_sink) & ((i_x < x_start) | (i_x >= x_end) | (i_y >= y_total));
        return out;
#else
        if((i_x < sink) && (i_x < x_end) && (y < y_total) && i_y < x_total)
            return false;
        else
            return i_x < x_start || i_x >= x_end || i_y >= y_total;
#endif
    }

    // if current tile is at the edge, means need per-pixel mask check.
    // otherwise no need to check per-pixel
    // Attention! assume the idex passed in this function is with in range of GetTileRangeAlongX/Y()
    // can be used as a fast-path to decide if do per-pixel check or not
    template <index_t TileHeight, index_t TileWidth>
    CK_TILE_HOST_DEVICE constexpr auto
    IsEdgeTile(index_t i_y, index_t i_x, number<TileHeight>, number<TileWidth>) const
    {
        if constexpr(!IsMasking)
        {
            // the only case that need do following compare is under kPadSeqLenK
            // ... for non-masking kernel.
            // return (i_x < x_total) && ((i_x + TileWidth) > x_total);

            // TODO: no need to check begin
            return (static_cast<long_index_t>(i_x) + TileWidth) > x_total;
        }
        else
        {
            // check top-right corner > x or left-borrom corner < x
            const long_index_t i_x_end = static_cast<long_index_t>(i_x) + TileWidth;
            const long_index_t i_y_end = static_cast<long_index_t>(i_y) + TileHeight;
            // index_t x_end    = min(i_y + x, x_total);

            bool top_right_edge   = i_x_end > min(static_cast<long_index_t>(i_y) + x,
                                                static_cast<long_index_t>(x_total));
            bool bottom_left_edge = i_y_end > min(static_cast<long_index_t>(i_x) + y,
                                                  static_cast<long_index_t>(y_total));
            // bool is_partial_out_of_bound = i_x_end > x_end; // only consider right-pad for now

            return top_right_edge || bottom_left_edge;
        }
    }

    // IsEdgeTile, but rows at or past y_total are ignored when deciding whether the tile needs
    // the per-pixel mask. The caller must never store those rows. Without masking this is
    // IsEdgeTile: the scheduled TDM pipelines also call it for padded key lengths.
    template <index_t TileWidth>
    CK_TILE_HOST_DEVICE constexpr auto
    IsEdgeTileForValidRows(index_t i_y, index_t i_x, index_t tile_height, number<TileWidth>) const
    {
        if constexpr(!IsMasking)
            return (static_cast<long_index_t>(i_x) + TileWidth) > x_total;
        const long_index_t i_x_end = static_cast<long_index_t>(i_x) + TileWidth;
        const long_index_t i_y_end =
            min(static_cast<long_index_t>(i_y) + tile_height, static_cast<long_index_t>(y_total));
        const long_index_t x_bound =
            min(static_cast<long_index_t>(i_y) + x, static_cast<long_index_t>(x_total));
        const long_index_t y_bound = static_cast<long_index_t>(i_x) + y;
        return (i_x_end > x_bound) || (i_y_end > y_bound);
    }

    template <index_t TileHeight, index_t TileWidth>
    CK_TILE_HOST_DEVICE constexpr auto IsEdgeTileForValidRows(index_t i_y,
                                                              index_t i_x,
                                                              number<TileHeight>,
                                                              number<TileWidth> tile_width) const
    {
        return IsEdgeTileForValidRows(i_y, i_x, index_t{TileHeight}, tile_width);
    }

    template <index_t TileWidth>
    CK_TILE_HOST_DEVICE constexpr auto
    GetInteriorTileRangeForValidRows(index_t i_y, index_t tile_height, number<TileWidth>) const
    {
        static_assert(IsMasking, "without a mask only the key tail makes an edge tile");
        const long_index_t i_y_end =
            min(static_cast<long_index_t>(i_y) + tile_height, static_cast<long_index_t>(y_total));
        const long_index_t x_end =
            min(static_cast<long_index_t>(i_y) + x, static_cast<long_index_t>(x_total));
        const long_index_t first = clamp<long_index_t>(i_y_end - y, 0, x_total);
        const long_index_t last  = x_end - TileWidth;
        const index_t width = last >= first ? static_cast<index_t>(last - first + 1) : index_t{0};
        return ck_tile::make_tuple(static_cast<index_t>(first), width);
    }

    template <index_t TileHeight, index_t TileWidth>
    CK_TILE_HOST_DEVICE constexpr auto GetInteriorTileRangeForValidRows(
        index_t i_y, number<TileHeight>, number<TileWidth> tile_width) const
    {
        return GetInteriorTileRangeForValidRows(i_y, index_t{TileHeight}, tile_width);
    }

    // the key sequence length, i.e. one past the last valid X index
    CK_TILE_HOST_DEVICE constexpr index_t GetXTotal() const { return x_total; }
    CK_TILE_HOST_DEVICE constexpr index_t GetYTotal() const { return y_total; }
    // in-window elements satisfy -y < i_x - i_y < x
    CK_TILE_HOST_DEVICE constexpr index_t GetWindowY() const { return y; }
    CK_TILE_HOST_DEVICE constexpr index_t GetWindowX() const { return x; }
    CK_TILE_HOST_DEVICE constexpr index_t GetSink() const { return sink; }

    private:
    // Split i_split of [start, end) when the splits take equal runs of whole tiles from start.
    template <index_t TileWidth, typename NumSplits>
    CK_TILE_HOST_DEVICE constexpr auto SplitTileRange(index_t start,
                                                      index_t end,
                                                      number<TileWidth>,
                                                      const NumSplits& num_splits,
                                                      index_t i_split) const
    {
        constexpr long_index_t w = TileWidth;
        const long_index_t span  = ck_tile::max(
            static_cast<long_index_t>(end) - static_cast<long_index_t>(start), long_index_t{0});
        const index_t num_tiles = static_cast<index_t>(integer_divide_ceil(span, w));
        const long_index_t split_size =
            static_cast<long_index_t>(
                ck_tile::max(index_t{1}, detail::split_divide_ceil(num_tiles, num_splits))) *
            w;
        const long_index_t split_start_64 =
            static_cast<long_index_t>(start) + split_size * static_cast<long_index_t>(i_split);
        const index_t split_start =
            static_cast<index_t>(ck_tile::min(static_cast<long_index_t>(end), split_start_64));
        const index_t split_end = static_cast<index_t>(
            ck_tile::min(static_cast<long_index_t>(end), split_start_64 + split_size));

        return ck_tile::make_tuple(split_start, ck_tile::min(x_total, split_end));
    }

    index_t y, x, sink;
    index_t y_total, x_total;
};

// A SimplifiedGenericAttentionMask seen by one split of the split-KV kernel: the tile range
// along X is the split's share of the mask range. With kMergedRows, the rows are the q heads of
// one kv head at query position 0 (seqlen_q == 1), so every row takes the mask of row 0.
// NumSplits_: index_t, or SplitCountMdiv to divide by the host's magic numbers.
template <typename Mask_, bool kMergedRows_, typename NumSplits_ = index_t>
struct SplitKVAttentionMask
{
    using Mask = remove_cvref_t<Mask_>;

    static constexpr bool IsMasking   = Mask::IsMasking;
    static constexpr bool kMergedRows = kMergedRows_;

    static constexpr const char* name = Mask::name;

    CK_TILE_HOST_DEVICE
    SplitKVAttentionMask(const Mask& mask_, const NumSplits_& num_splits_, index_t i_split_)
        : mask(mask_), num_splits(num_splits_), i_split(i_split_)
    {
    }

    template <index_t YTile, index_t XTile>
    CK_TILE_HOST_DEVICE constexpr auto
    GetTileRangeAlongX(index_t i_y, number<YTile>, number<XTile>) const
    {
        if constexpr(kMergedRows)
            return mask.GetSplitTileRangeAlongX(
                0, number<1>{}, number<XTile>{}, num_splits, i_split);
        else
            return mask.GetSplitTileRangeAlongX(
                i_y, number<YTile>{}, number<XTile>{}, num_splits, i_split);
    }

    CK_TILE_HOST_DEVICE constexpr auto IsOutOfBound(index_t i_y, index_t i_x) const
    {
        return mask.IsOutOfBound(kMergedRows ? 0 : i_y, i_x);
    }

    template <index_t TileHeight, index_t TileWidth>
    CK_TILE_HOST_DEVICE constexpr auto
    IsEdgeTile(index_t i_y, index_t i_x, number<TileHeight>, number<TileWidth>) const
    {
        if constexpr(kMergedRows)
            return mask.IsEdgeTile(0, i_x, number<1>{}, number<TileWidth>{});
        else if constexpr(IsMasking)
            return mask.IsEdgeTileForValidRows(i_y, i_x, number<TileHeight>{}, number<TileWidth>{});
        else
            return mask.IsEdgeTile(i_y, i_x, number<TileHeight>{}, number<TileWidth>{});
    }

    CK_TILE_HOST_DEVICE constexpr index_t GetXTotal() const { return mask.GetXTotal(); }

    private:
    Mask mask;
    NumSplits_ num_splits;
    index_t i_split;
};

// clang-format off
namespace impl {
    template <bool IsMasking_> struct SimplifiedRatioMaskName;
    template<> struct SimplifiedRatioMaskName<false> { static constexpr const char * name = "nomask"; };
    template<> struct SimplifiedRatioMaskName<true> { static constexpr const char * name = "mask"; };
}
// clang-format on

// this version is used for cases that the step length of y-direction changes greater than one. It
// means that the mask is not a regular triangular matrix.

// clang-format off
/*  y_ratio is used to describe the step length of y-direction changes
    in certain performance optimization scenarios like merging seqlen 
    and qk_head_ratio, for example:

    x=1/y=6/y_ratio=2(top-left)
    1 * * * * * * * 
    1 * * * * * * *
    1 1 * * * * * * 
    1 1 * * * * * *
    1 1 1 * * * * *
    1 1 1 * * * * *

*/
// clang-format on
template <bool IsMasking_ = true>
struct SimplifiedRatioAttentionMask
{
    static constexpr bool IsMasking = IsMasking_; // false will disable masking

    static constexpr const char* name = impl::SimplifiedRatioMaskName<IsMasking>::name;

    CK_TILE_HOST_DEVICE SimplifiedRatioAttentionMask(index_t y_total_, index_t x_total_)
        : SimplifiedRatioAttentionMask(0, 0, y_total_, x_total_, 0, 1, mdiv{})
    {
    }

    CK_TILE_HOST_DEVICE
    SimplifiedRatioAttentionMask(
        index_t y_real_, index_t x_, index_t y_total_, index_t x_total_, mdiv y_ratio_mdiv_)
        : SimplifiedRatioAttentionMask(/*y_=*/y_real_ * static_cast<index_t>(y_ratio_mdiv_.get()),
                                       /*x_=*/x_,
                                       /*y_total_=*/y_total_,
                                       /*x_total_=*/x_total_,
                                       /*y_real_=*/y_real_,
                                       /*y_ratio_=*/static_cast<index_t>(y_ratio_mdiv_.get()),
                                       /*y_ratio_mdiv_=*/y_ratio_mdiv_)

    {
    }
    CK_TILE_HOST_DEVICE
    SimplifiedRatioAttentionMask(index_t y_,
                                 index_t x_,
                                 index_t y_total_,
                                 index_t x_total_,
                                 index_t y_real_,
                                 index_t y_ratio_,
                                 mdiv y_ratio_mdiv_)
        : y(y_),
          x(x_),
          y_total(y_total_),
          x_total(x_total_),
          y_real(y_real_),
          y_ratio(y_ratio_),
          y_ratio_mdiv(y_ratio_mdiv_)
    {
    }

    // to get the loop length along X axis, return index:[start, end), end-start=length
    // use this if need loop over X axis tile by tile (like k-seqlen loopover)
    // TODO: x_end still could be negative, so end-start could be negative(need check)
    template <index_t YTile, index_t XTile>
    CK_TILE_HOST_DEVICE constexpr auto
    GetTileRangeAlongX(index_t i_y, number<YTile>, number<XTile>) const
    {
        if constexpr(!IsMasking)
        {
            return ck_tile::make_tuple(0, x_total);
        }
        else
        {
            // get the tile start/end range assum we loop over along X tile by tile
            index_t x_start = [&]() {
                index_t tmp =
                    max(-y_real +
                            static_cast<index_t>(y_ratio_mdiv.div(static_cast<uint32_t>(i_y))) + 1,
                        0);

                return (tmp / XTile) * XTile; // round to tile aligned
            }();

            // TODO: end could be negative, we ignore clamp here, and let caller to check
            //      ... in which case end-start is negative
            index_t x_end = [&]() {
                uint32_t y_offset = i_y + YTile - 1;
                index_t tmp = min(static_cast<index_t>(y_ratio_mdiv.div(y_offset)) + x, x_total);
                return ((tmp + XTile - 1) / XTile) * XTile;
            }();

            return ck_tile::make_tuple(x_start, x_end);
        }
    }

    // to get the loop length along Y axis, return index:[start, end), end-start=length
    // use this if need loop over Y axis tile by tile (like q-seqlen loopover)
    // TODO: y_end still could be negative, so end-start could be negative(need check)
    template <index_t YTile, index_t XTile>
    CK_TILE_HOST_DEVICE constexpr auto
    GetTileRangeAlongY(index_t i_x, number<YTile>, number<XTile>) const
    {
        if constexpr(!IsMasking)
        {
            return ck_tile::make_tuple(0, y_total);
        }
        else
        {
            // get the tile start/end range assum we loop over along Y tile by tile
            index_t y_start = [&]() {
                index_t tmp = max((-x + i_x + 1) * y_ratio, 0);
                return (tmp / YTile) * YTile; // round to tile aligned
            }();

            // TODO: end could be negative, we ignore clamp here, and let caller to check
            //      ... in which case end-start is negative
            index_t y_end = [&]() {
                index_t tmp = min((i_x + XTile - 1) * y_ratio + y, y_total);
                return ((tmp + YTile - 1) / YTile) * YTile;
            }();

            return ck_tile::make_tuple(y_start, y_end);
        }
    }

    // per-pixel check if out-of-bound, if true, need mask a value(like -INF)
    CK_TILE_HOST_DEVICE constexpr auto IsOutOfBound(index_t i_y, index_t i_x) const
    {
        if constexpr(!IsMasking)
        {
            return i_x >= x_total;
        }
        else
        {
            index_t x_tmp   = static_cast<index_t>(y_ratio_mdiv.div(static_cast<uint32_t>(i_y)));
            index_t x_start = -y_real + x_tmp + 1;
            index_t x_end   = min(x_tmp + x,
                                x_total); // need min in case x is padded
            return i_x < x_start || i_x >= x_end || i_y >= y_total;
        }
    }

    // if current tile is at the edge, means need per-pixel mask check.
    // otherwise no need to check per-pixel
    // Attention! assume the idex passed in this function is with in range of GetTileRangeAlongX/Y()
    // can be used as a fast-path to decide if do per-pixel check or not
    template <index_t TileHeight, index_t TileWidth>
    CK_TILE_HOST_DEVICE constexpr auto
    IsEdgeTile(index_t i_y, index_t i_x, number<TileHeight>, number<TileWidth>) const
    {
        if constexpr(!IsMasking)
        {
            // the only case that need do following compare is under kPadSeqLenK
            // ... for non-masking kernel.
            // return (i_x < x_total) && ((i_x + TileWidth) > x_total);

            return (i_x + TileWidth) > x_total;
        }
        else
        {
            // check top-right corner > x or left-borrom corner < x
            index_t i_x_end = i_x + TileWidth;
            index_t i_y_end = i_y + TileHeight;
            // index_t x_end    = min(i_y + x, x_total);
            uint32_t y_tmp      = static_cast<uint32_t>(i_y);
            bool top_right_edge = i_x_end > min(static_cast<index_t>(y_ratio_mdiv.div(y_tmp)) + x,
                                                x_total); // consider right pad
            bool bottom_left_edge =
                i_y_end > min(i_x * y_ratio + y, y_total); // consider bottom pad
            return top_right_edge || bottom_left_edge;
        }
    }

    private:
    index_t y, x;
    index_t y_total, x_total;
    // y_real is vertical axis before multiplying y_ratio. y_real * y_ratio = y
    index_t y_real;
    index_t y_ratio;
    mdiv y_ratio_mdiv;
};

template <typename>
struct is_generic_attention_mask : std::false_type
{
};

template <bool IsMasking, bool IsLocal>
struct is_generic_attention_mask<GenericAttentionMask<IsMasking, IsLocal>> : std::true_type
{
};

template <typename Mask>
static constexpr bool is_generic_attention_mask_v = is_generic_attention_mask<Mask>::value;

// TODO: prefer use this function in host code
// can convert from the FA style left/right to our generic coordinate
// if left_size < 0 && right_size = 0, it is normal causal mask
// local is left_size >=0 or right_size >=0
CK_TILE_HOST_DEVICE constexpr auto
make_generic_attention_mask_coordinates_from_lr_window(index_t left_size,
                                                       index_t right_size,
                                                       index_t sink_size,
                                                       index_t y_total,
                                                       index_t x_total,
                                                       bool is_top_left = true)
{
    // TODO: below should all use sgpr arithmetic
    index_t left_size_tmp  = is_top_left ? y_total - 1 : x_total - 1;
    index_t right_size_tmp = is_top_left ? x_total - 1 : y_total - 1;

    left_size  = left_size < 0 ? left_size_tmp : left_size;
    right_size = right_size < 0 ? right_size_tmp : right_size;

    index_t x_tmp = is_top_left ? 0 : x_total - y_total;
    index_t y_tmp = is_top_left ? 0 : y_total - x_total;

    constexpr std::int64_t kMaskCoordClamp = 0x3FFFFFFF;
    const std::int64_t x64 =
        std::int64_t{1} + static_cast<std::int64_t>(right_size) + static_cast<std::int64_t>(x_tmp);
    const std::int64_t y64 =
        std::int64_t{1} + static_cast<std::int64_t>(left_size) + static_cast<std::int64_t>(y_tmp);
    index_t x = static_cast<index_t>(max(-kMaskCoordClamp, min(kMaskCoordClamp, x64)));
    index_t y = static_cast<index_t>(max(-kMaskCoordClamp, min(kMaskCoordClamp, y64)));

    return ck_tile::make_tuple(y, x, sink_size, y_total, x_total);
}

template <typename MaskType>
CK_TILE_HOST_DEVICE constexpr auto
make_generic_attention_mask_from_lr_window(index_t left_size,
                                           index_t right_size,
                                           index_t sink_size,
                                           index_t y_total,
                                           index_t x_total,
                                           bool is_top_left = true)
{
    auto r = make_generic_attention_mask_coordinates_from_lr_window(
        left_size, right_size, sink_size, y_total, x_total, is_top_left);
    return MaskType{r.at(number<0>{}), r.at(number<1>{}), sink_size, y_total, x_total};
}

template <typename MaskType>
CK_TILE_HOST_DEVICE constexpr auto
make_generic_attention_mask_from_lr_window(index_t left_size,
                                           index_t right_size,
                                           index_t y_total,
                                           index_t x_total,
                                           bool is_top_left = true)
{
    auto r = make_generic_attention_mask_coordinates_from_lr_window(
        left_size, right_size, 0, y_total, x_total, is_top_left);
    return MaskType{r.at(number<0>{}), r.at(number<1>{}), 0, y_total, x_total};
}

template <typename Mask>
struct attention_mask_has_left_window : std::bool_constant<Mask::IsMasking>
{
};

template <bool IsMasking, bool IsLocal>
struct attention_mask_has_left_window<GenericAttentionMask<IsMasking, IsLocal>>
    : std::bool_constant<IsMasking && IsLocal>
{
};

struct AttentionMaskDiagOffsets
{
    std::int32_t left_off  = -0x3FFFFFFF;
    std::int32_t right_off = 0x3FFFFFFF;
};

struct AttentionTileMaskRange
{
    std::int32_t valid_q         = 0;
    std::int32_t min_k           = 0;
    std::int32_t max_k           = -1;
    std::int32_t first_tile      = 0;
    std::int32_t last_tile       = -1;
    std::int32_t k_start         = 0;
    std::int32_t num_tiles       = 0;
    std::int32_t num_left_masked = 0;
    std::int32_t num_steady      = 0;
    bool has_valid_kv            = false;
};

// Derive signed 32-bit diagonal window offsets (valid keys satisfy q + left_off <= k <= q +
// right_off) directly from a block_masking mask object using overflow-safe 64-bit arithmetic.
template <typename MaskType>
CK_TILE_HOST_DEVICE constexpr AttentionMaskDiagOffsets
make_attention_mask_diag_offsets(const MaskType& mask)
{
    constexpr std::int64_t kClamp = 0x3FFFFFFF;
    AttentionMaskDiagOffsets out{};
    if constexpr(MaskType::IsMasking)
    {
        const std::int64_t y_total = static_cast<std::int64_t>(mask.GetYTotal());
        const std::int64_t x_total = static_cast<std::int64_t>(mask.GetXTotal());
        if constexpr(attention_mask_has_left_window<MaskType>::value)
        {
            const std::int64_t y = static_cast<std::int64_t>(mask.GetWindowY());
            if(y < y_total)
            {
                const std::int64_t lo = std::int64_t{1} - y;
                out.left_off          = static_cast<std::int32_t>(max(-kClamp, min(kClamp, lo)));
            }
        }
        const std::int64_t x = static_cast<std::int64_t>(mask.GetWindowX());
        if(x < x_total)
        {
            const std::int64_t hi = x - std::int64_t{1};
            out.right_off         = static_cast<std::int32_t>(max(-kClamp, min(kClamp, hi)));
        }
    }
    return out;
}

// Compute the active K range, tile bounds, and left-masked / fully-unmasked steady tile counts
// for query tile [q_orig, min(q_orig + TileM, y_total)) from a block_masking mask.
template <index_t TileM, index_t TileN, typename MaskType>
CK_TILE_HOST_DEVICE constexpr AttentionTileMaskRange compute_attention_tile_mask_range(
    const MaskType& mask, AttentionMaskDiagOffsets offs, index_t q_orig)
{
    static_assert(
        TileM > 0 && TileN > 0 && (TileN & (TileN - 1)) == 0,
        "compute_attention_tile_mask_range requires positive TileM and power-of-two TileN");
    AttentionTileMaskRange out{};
    const std::int32_t sq    = static_cast<std::int32_t>(mask.GetYTotal());
    const std::int32_t sk    = static_cast<std::int32_t>(mask.GetXTotal());
    const std::int32_t q_end = min(static_cast<std::int32_t>(q_orig) + TileM, sq);
    out.valid_q              = max(std::int32_t{0}, q_end - static_cast<std::int32_t>(q_orig));
    if(out.valid_q <= 0 || sk <= 0)
        return out;

    const std::int64_t min_k64 =
        static_cast<std::int64_t>(q_orig) + static_cast<std::int64_t>(offs.left_off);
    const std::int64_t max_k64 =
        static_cast<std::int64_t>(q_end - 1) + static_cast<std::int64_t>(offs.right_off);
    out.min_k = static_cast<std::int32_t>(max(std::int64_t{0}, min_k64));
    out.max_k = static_cast<std::int32_t>(min(static_cast<std::int64_t>(sk) - 1, max_k64));
    if(out.min_k > out.max_k)
        return out;

    out.has_valid_kv = true;
    out.first_tile   = out.min_k / TileN;
    out.last_tile    = out.max_k / TileN;
    out.k_start      = out.first_tile * TileN;
    out.num_tiles    = out.last_tile - out.first_tile + 1;

    // Tile t ([k_t, k_t + TileN - 1]) is fully unmasked for all valid rows in [q_orig, q_end-1]
    // iff k_t >= (q_end - 1) + offs.left_off AND k_t + (TileN - 1) <= min(q_orig + offs.right_off,
    // sk - 1).
    const std::int64_t req_left_k =
        static_cast<std::int64_t>(q_end - 1) + static_cast<std::int64_t>(offs.left_off);
    const std::int64_t req_right_k =
        min(static_cast<std::int64_t>(q_orig) + static_cast<std::int64_t>(offs.right_off),
            static_cast<std::int64_t>(sk) - 1);
    std::int32_t steady_first = out.first_tile;
    if(req_left_k > static_cast<std::int64_t>(out.k_start))
    {
        steady_first = static_cast<std::int32_t>((req_left_k + (TileN - 1)) / TileN);
    }
    std::int32_t steady_last_excl = out.first_tile;
    if(req_right_k >= (TileN - 1))
    {
        steady_last_excl = static_cast<std::int32_t>((req_right_k - (TileN - 1)) / TileN) + 1;
    }
    steady_first        = max(out.first_tile, min(out.last_tile + 1, steady_first));
    steady_last_excl    = max(steady_first, min(out.last_tile + 1, steady_last_excl));
    out.num_left_masked = steady_first - out.first_tile;
    out.num_steady      = steady_last_excl - steady_first;
    return out;
}
} // namespace ck_tile
