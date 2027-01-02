#pragma once

#include "bunnies_mi400_info.hpp"
#include "grid_limit_values.h"
#include "hipconv/conv_params.hpp"
#include "mathutil.h"

#include <algorithm>
#include <cstdint>

namespace hipconv::cdna5::direct_wgrad
{

using arch_info = bunnies::mi400_info;

// Batch splits that the kernel gives images to. Each split takes divup(n, splits) consecutive
// images, so the last splits of a launch can be left with none.
constexpr int active_splits(int n, int splits)
{
    return divup(n, divup(n, splits));
}

// Elements of dW: G × K/G filters of R × S × C/G.
inline int64_t dw_elems(const ConvParams& par)
{
    return int64_t{par.k} * par.kh * par.kw * par.channels_per_group();
}

// fp32 partials each reduce_partials_cdna5 thread loads and sums as one vector.
constexpr int reduce_vec_elems = 4;

// Elements between the fp32 partials of two slices in the workspace: dW's elements rounded up to
// whole reduce_vec_elems vectors, which keeps reduce_partials_cdna5's loads aligned.
constexpr int64_t partial_stride(int64_t dw_elems)
{
    return divup(dw_elems, int64_t{reduce_vec_elems}) * reduce_vec_elems;
}

// Kernel configuration parameters.
struct Config
{
    // Assign default values to avoid -Wmissing-designated-field-initializers warnings.
    int kh           = 0;
    int kw           = 0;
    int wmma_size_c  = 16;
    int wmma_size_k  = 16;
    int wmma_size_q  = 32;
    int tile_size_c  = 64;
    int tile_size_k  = 128;
    int tiles_c      = 2;
    int tiles_k      = 4;
    int tiles_p      = 1; // 2: the two ranks take alternate P rows of the same C x K tile.
    int ring_size_p  = 16;
    int chunk_size_p = 4;
    // Source storage width: 2 for fp16/bf16, 4 for tf32 (stored as fp32) or fp32. At 4 bytes,
    // wmma_size_q selects the type: 32 for tf32, whose bf16 planes the 16x16x32 WMMA reads, and
    // 16 for fp32, which runs the 16x16x4 fp32 WMMA wmma_size_q / 4 times per Q window.
    int elem_bytes  = 2;
    int tile_size_r = kh; // Filter rows one workgroup covers: kh, or 1 for the one-row variants.
    // Stride and dilation of the input after subsampling by gcd(stride, dilation) (subsample.hpp).
    int stride_h    = 1;
    int stride_w    = 1;
    int dilation_h  = 1;
    int dilation_w  = 1;
    int ring_size_h = 0; // Input ring, in input rows; 0 takes ring_size_p.
    constexpr bool is_fp32() const { return elem_bytes == 4 && wmma_size_q == 16; }
    // The Q extent of one WMMA: the Q window, or for fp32 the K of v_wmma_f32_16x16x4_f32, which
    // then takes q_blocks WMMAs per Q window.
    static constexpr int fp32_wmma_q = 4;
    constexpr int wmma_q() const { return is_fp32() ? fp32_wmma_q : wmma_size_q; }
    constexpr int q_blocks() const { return wmma_size_q / wmma_q(); }
    constexpr auto tiles() const { return tiles_c * tiles_k * tiles_p; }
    constexpr int block_size() const { return tiles() * arch_info::wave_size; }
    // The waves of a workgroup go round robin over the SIMDs of its WGP.
    constexpr int waves_per_simd() const { return tiles() / arch_info::simds_per_wgp; }
    constexpr auto reg_stride_c() const { return tile_size_c / tiles_c; }
    constexpr auto reg_stride_k() const { return tile_size_k / tiles_k; }
    constexpr auto reg_tiles_c() const { return reg_stride_c() / wmma_size_c; }
    constexpr auto reg_tiles_k() const { return reg_stride_k() / wmma_size_k; }
    constexpr auto a_frags() const { return tile_size_r * kw * reg_tiles_c(); }
    constexpr int in_ring_rows() const { return ring_size_h != 0 ? ring_size_h : ring_size_p; }
    // Input ring rows per output row.
    //
    // A one-row workgroup reads one input subgrid, the tap-0 round of a stride_h convolution,
    // addressed as a stride-1 axis (docs/algorithms/details/direct/cdna5/direct-wgrad-stride.md).
    constexpr int ring_stride_h() const { return tile_size_r == 1 ? 1 : stride_h; }
    // Input rows between the starts of consecutive chunks.
    constexpr int chunk_rows_h() const { return chunk_size_p * ring_stride_h(); }
    // Input pixels one Q window reads.
    constexpr int input_w() const
    {
        return (wmma_size_q - 1) * stride_w + (kw - 1) * dilation_w + 1;
    }
    // Input rows the filter-row block reads below an output row's first one.
    constexpr int halo_rows() const { return (tile_size_r - 1) * dilation_h; }
    // Chunks of dY and of input the kernel loads before an item's first iteration (its
    // prefill_factor). Only TF32 splits its operands, which takes at least two.
    constexpr int prefill_chunks() const
    {
        return std::max(
            elem_bytes == 4 && !is_fp32() ? 2 : 1,
            divup((chunk_size_p - 1) * ring_stride_h() + halo_rows() + 1, chunk_rows_h()));
    }

    static constexpr int reserved_vgprs = 64; // Addresses and loop state.
    static constexpr int acc_bytes      = 4;  // fp32 accumulators for every operand type.
    // WMMA operands: fp16, bf16 or a TF32 bf16 plane, or fp32 as staged.
    constexpr int plane_bytes() const { return is_fp32() ? 4 : 2; }
    // Per-lane VGPRs of one WMMA fragment of rows x cols elements of the given width.
    static constexpr int frag_vgprs(int rows, int cols, int bytes)
    {
        return rows * cols * bytes / (arch_info::wave_size * arch_info::dword_size);
    }
    // Planes per operand: TF32 splits each element into big and small bf16.
    constexpr int planes() const { return elem_bytes / plane_bytes(); }
    // A plane of A or B over a whole Q window, which fp32 holds as wmma_size_q / 4 fragments.
    constexpr int a_plane_vgprs() const
    {
        return frag_vgprs(wmma_size_c, wmma_size_q, plane_bytes());
    }
    constexpr int b_plane_vgprs() const
    {
        return frag_vgprs(wmma_size_q, wmma_size_k, plane_bytes());
    }
    constexpr int acc_vgprs() const { return frag_vgprs(wmma_size_c, wmma_size_k, acc_bytes); }
    // VGPRs of a wave's a_frags A, reg_tiles_k B and a_frags * reg_tiles_k C fragments, with
    // a_planes planes of A in registers at a time.
    constexpr int tile_vgprs(int a_planes) const
    {
        return a_frags() * (a_planes * a_plane_vgprs() + reg_tiles_k() * acc_vgprs()) +
               reg_tiles_k() * planes() * b_plane_vgprs();
    }
    // TF32 loads A's big and small planes in turn when the split tiles would not fit in the VGPRs
    // a wave gets with waves_per_simd waves per SIMD, less the reserve the selector's residency
    // estimate also assumes.
    constexpr bool plane_passes() const
    {
        return planes() > 1 &&
               tile_vgprs(planes()) >
                   arch_info::vgprs_per_simd_lane / waves_per_simd() - reserved_vgprs;
    }
    // Passes over A's planes per step, and the planes of A each pass holds in registers: 1 and 1
    // for 16 bits, 1 and 2 for TF32, 2 and 1 for TF32 with plane passes.
    constexpr int a_passes() const { return plane_passes() ? planes() : 1; }
    constexpr int a_planes() const { return planes() / a_passes(); }
    // LDS layout, in elements of the operand type. The dY ring holds ring_size_p rows and the input
    // ring in_ring_rows; the epilogue reuses the same LDS to stage the fp32 dW tile, one copy per
    // P rank. Ring pixels are padded so that the operand reads, ds_load_tr16_b128 or fp32's
    // ds_load_b32, are free of bank conflicts: dY by lds_pad_dwords, input by in_lds_pad_dwords;
    // dW rows by four dwords. fp32's reads are in
    // docs/algorithms/details/direct/cdna5/direct-wgrad-fp32.md.
    // The shapes and strides are in named LDS modes, so they are defined in lds_layout.hpp, which
    // the kernel and the selector include; host-only code sees just these declarations.
    static constexpr int lds_pad_dwords    = 8;
    static constexpr int dw_lds_pad_dwords = 4;
    // At stride_w 2, consecutive q read input pixels 2 apart, and 4 dwords keep the
    // ds_load_tr16_b128 reads free of bank conflicts
    // (docs/algorithms/details/direct/cdna5/direct-wgrad-stride.md).
    constexpr int in_lds_pad_dwords() const { return stride_w == 2 ? 4 : lds_pad_dwords; }
    constexpr auto dy_lds_shape() const;
    constexpr auto dy_lds_stride() const;
    constexpr int dy_lds_size() const;
    constexpr auto in_lds_shape() const;
    constexpr auto in_lds_stride() const;
    constexpr int in_lds_size() const;
    constexpr auto dw_lds_shape() const;
    constexpr auto dw_lds_stride() const; // In fp32 elements.
    constexpr int dw_lds_size() const;
    constexpr int lds_elems() const;
    constexpr int lds_bytes() const;
    // Grid x of the launch: channel blocks.
    int64_t blocks_c(const ConvParams& par) const
    {
        return divup(int64_t(par.channels_per_group()), int64_t(tile_size_c));
    }
    // Grid y of the launch: filter blocks, row blocks and groups.
    int64_t grid_y(const ConvParams& par) const
    {
        return divup(int64_t(par.filters_per_group()), int64_t(tile_size_k)) * (kh / tile_size_r) *
               par.groups;
    }
    // Whether the launch grid stays within the limits grid_fits checks: grid y, which a one-row
    // variant multiplies by kh, and the work items of grid x. Grid z, the batch splits, stays
    // below the compute unit count.
    bool fits_launch(const ConvParams& par) const
    {
        return grid_y(par) <= max_grid_yz &&
               blocks_c(par) * block_size() <= int64_t(max_grid_x_items);
    }
    // Whether the kernel's int row and column counters fit in 32 bits. They stay below
    // h + 2 × pad_h + 2 × in_ring_rows and w + 2 × pad_w + 2 × input_w, which bound
    // reduce_axes's arithmetic too.
    bool fits_counters(const ConvParams& par) const
    {
        return int64_t(par.h) + 2 * int64_t(par.pad_h) + 2 * in_ring_rows() <= INT32_MAX &&
               int64_t(par.w) + 2 * int64_t(par.pad_w) + 2 * input_w() <= INT32_MAX;
    }
    // Workgroups per batch split: grid x times grid y.
    int64_t blocks(const ConvParams& par) const { return blocks_c(par) * grid_y(par); }
    // Batch splits of the launch grid: about one workgroup per compute unit, at most one split
    // per image. The launch and the selector's cost model both use it.
    int batch_splits(const ConvParams& par, int cu_count) const
    {
        return static_cast<int>(
            std::min<int64_t>(par.n, std::max<int64_t>(1, cu_count / blocks(par))));
    }
    // Fewest chunks of output rows a row split reduces. A split pays the prefill and the halo of a
    // fresh item, which a shorter one cannot amortize.
    static constexpr int min_row_split_chunks = 2;
    // Workgroups that share a WGP: 320 KiB of LDS and 1024 VGPRs per SIMD lane, with the eight
    // waves of a workgroup spread over its four SIMDs, two per SIMD. Registers count the
    // accumulators and operand tiles plus a reserve for addresses and loop state, rounded to the
    // allocation granule. Defined in lds_layout.hpp, with lds_bytes.
    int residency() const;
    // How a launch divides each batch split's reduction over the output: row_splits segments of
    // output rows times col_splits segments of whole Q windows, all of one image group.
    struct SplitPlan
    {
        int rows, cols;
    };
    // The plan of the launch grid: each batch split divides among as many workgroups as fill the
    // residency() workgroups each WGP holds, choosing the rows and columns that minimize the
    // longest workgroup's chunks times windows. Each slice stores an fp32 partial to the
    // workspace (writes_partials).
    // docs/algorithms/details/direct/cdna5/direct-wgrad-row-splits.md has the rule. Defined in
    // lds_layout.hpp.
    SplitPlan split_plan(const ConvParams& par, int cu_count) const;
    int row_splits(const ConvParams& par, int cu_count) const
    {
        return split_plan(par, cu_count).rows;
    }
    int col_splits(const ConvParams& par, int cu_count) const
    {
        return split_plan(par, cu_count).cols;
    }
    // Extent of grid z: the batch splits times the row and column splits.
    int grid_z(const ConvParams& par, int cu_count) const
    {
        const auto plan = split_plan(par, cu_count);
        return batch_splits(par, cu_count) * plan.rows * plan.cols;
    }
    // Whether the slices store fp32 partials for reduce_partials_cdna5 to sum. A 16-bit dW does
    // with more than one slice. An fp32 dW does only when the plan divides rows or columns;
    // otherwise its batch splits add into it atomically.
    bool writes_partials(const ConvParams& par, int cu_count) const
    {
        const auto plan  = split_plan(par, cu_count);
        const int slices = plan.rows * plan.cols;
        if(par.weight_grad_type == hipconv::DataType::fp32)
            return slices > 1;
        return batch_splits(par, cu_count) * slices > 1;
    }
};

} // namespace hipconv::cdna5::direct_wgrad
