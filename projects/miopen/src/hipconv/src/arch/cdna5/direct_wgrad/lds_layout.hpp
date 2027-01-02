#pragma once

#include "config.hpp"
#include "subsample.hpp"
#include "tensor_view.hpp"

#include <algorithm>

namespace hipconv::cdna5::direct_wgrad
{

// LDS modes
BUNNIES_DEFINE_MODE(Kblock, int)
BUNNIES_DEFINE_MODE(Cblock, int)
BUNNIES_DEFINE_MODE(Pblock, int)
BUNNIES_DEFINE_MODE(Qblock, int)
BUNNIES_DEFINE_MODE(Hring, int)
BUNNIES_DEFINE_MODE(Wpad, int)
BUNNIES_DEFINE_MODE(Rblock, int)
BUNNIES_DEFINE_MODE(Sblock, int)

// The LDS layout Config declares; the kernel stages its rings in it and the selector's residency
// estimate charges its size.

constexpr auto Config::dy_lds_shape() const
{
    return Pblock(ring_size_p) + Qblock(wmma_size_q) + Kblock(tile_size_k);
}
constexpr auto Config::dy_lds_stride() const
{
    const auto shape    = dy_lds_shape();
    const auto q_stride = Kblock(shape).get() + lds_pad_dwords * arch_info::dword_size / elem_bytes;
    const auto p_stride = Qblock(shape).get() * q_stride;
    return Pblock(p_stride) + Qblock(q_stride) + Kblock(1);
}
constexpr int Config::dy_lds_size() const
{
    return Pblock(dy_lds_shape()).get() * Pblock(dy_lds_stride()).get();
}

constexpr auto Config::in_lds_shape() const
{
    return Hring(in_ring_rows()) + Wpad(input_w()) + Cblock(tile_size_c);
}
constexpr auto Config::in_lds_stride() const
{
    const auto shape = in_lds_shape();
    const auto w_stride =
        Cblock(shape).get() + in_lds_pad_dwords() * arch_info::dword_size / elem_bytes;
    const auto h_stride = Wpad(shape).get() * w_stride;
    return Hring(h_stride) + Wpad(w_stride) + Cblock(1);
}
// One spare row past the ring: an input request starts w0_adj <= (kw - 1) × dilation_w pixels into
// a row and spills as many zeros onto the next one, past the ring from the last row (prefill_in).
constexpr int Config::in_lds_size() const
{
    const auto shape  = in_lds_shape();
    const auto stride = in_lds_stride();
    return Hring(shape).get() * Hring(stride).get() + Wpad(shape).get() * Wpad(stride).get();
}

// One dW copy per P rank; the epilogue sums them. K lies just above the padded C rows, so the 16
// filters of a fragment's ds_store_b128 fall in distinct bank groups
// (docs/algorithms/details/direct/cdna5/direct-wgrad-dw-staging.md).
constexpr auto Config::dw_lds_shape() const
{
    return Pblock(tiles_p) + Kblock(tile_size_k) + Rblock(tile_size_r) + Sblock(kw) +
           Cblock(tile_size_c);
}
constexpr auto Config::dw_lds_stride() const
{
    const auto shape    = dw_lds_shape();
    const auto k_stride = Cblock(shape).get() + dw_lds_pad_dwords;
    const auto s_stride = Kblock(shape).get() * k_stride;
    const auto r_stride = Sblock(shape).get() * s_stride;
    const auto p_stride = Rblock(shape).get() * r_stride;
    return Pblock(p_stride) + Kblock(k_stride) + Rblock(r_stride) + Sblock(s_stride) + Cblock(1);
}
constexpr int Config::dw_lds_size() const
{
    return Pblock(dw_lds_shape()).get() * Pblock(dw_lds_stride()).get() * acc_bytes / elem_bytes;
}

constexpr int Config::lds_elems() const
{
    return std::max(dy_lds_size() + in_lds_size(), dw_lds_size());
}
constexpr int Config::lds_bytes() const
{
    return elem_bytes * lds_elems();
}

inline int Config::residency() const
{
    // The compiler keeps about 4 VGPRs beyond a 16-bit kernel's operand tiles, but TF32's split
    // and plane code takes the 64 reserved_vgprs; each reproduces the compiled occupancy of every
    // entry of its width.
    const int reserve = elem_bytes == 2 ? 4 : reserved_vgprs;
    const int vgprs   = tile_vgprs(a_planes());
    const int alloc   = make_divisible(vgprs + reserve, arch_info::vgpr_alloc_granule);
    const int by_vgpr = arch_info::vgprs_per_simd_lane / alloc / waves_per_simd();
    const int lds     = make_divisible(lds_bytes(), arch_info::lds_alloc_granule);
    const int by_lds  = static_cast<int>(arch_info::lds_bytes) / lds;
    return std::max(1, std::min(by_lds, by_vgpr));
}

// Chunks of one row segment that its prefill and halo rows cost, in the plan's cost of a workgroup.
// A column split adds no segment, since a Q window is already an item. Measured flat from 0 to 1 on
// layers whose row and column plans differ, and worse above 1 on two of them.
constexpr double segment_halo_chunks = 0.5;

inline Config::SplitPlan Config::split_plan(const ConvParams& par, int cu_count) const
{
    const int64_t wgs      = blocks(par) * active_splits(par.n, batch_splits(par, cu_count));
    const int64_t fit      = std::max<int64_t>(1, int64_t(cu_count) * residency() / wgs);
    const int64_t chunks   = divup(int64_t(par.p), int64_t(chunk_size_p));
    const int64_t max_rows = std::max<int64_t>(1, chunks / min_row_split_chunks);
    const int valid_q      = std::max(0, tap_range(reduce_axes(par).w, par.q, 0, kw - 1).size());
    const int64_t windows  = std::max<int64_t>(1, divup(valid_q, wmma_size_q));

    SplitPlan best{1, 1};
    double best_cost = 1e30;
    for(int64_t cols = 1; cols <= std::min(windows, fit); ++cols)
    {
        const int64_t rows = std::min(fit / cols, max_rows);
        const double cost =
            double(divup(windows, cols)) * (double(divup(chunks, rows)) + segment_halo_chunks);
        if(cost <= best_cost) // Ties take the larger column split, which adds no halo rows.
        {
            best_cost = cost;
            best      = {static_cast<int>(rows), static_cast<int>(cols)};
        }
    }
    return best;
}

} // namespace hipconv::cdna5::direct_wgrad
