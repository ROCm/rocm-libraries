#include "config.hpp"
#include "config_table.hpp"
#include "config_desc.hpp"

#include "direction_field.h"
#include "kv_descriptor.h"
#include "grouped_conv_kernel.h"
#include "matrix_layout.h"
#include "swizzle.h"
#include "detail.h"
#include "types.h"
#include "../../bunnies_cdna4.hpp"
#include "../mfma_dispatch.h"
#include "../depth_taps.h"
#include "../../input_type_dispatch.h"
#include "../launch_cost.h"
#include "../input_ring.h"
#include "mathutil.h"
#include "launch_params.h"
#include "transpose_lds_layout.h"
#include "memory.h"
#include "packed_ops.h"
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

namespace hipconv::cdna4::grouped_4c
{

using namespace hipconv;
using namespace hipconv::cdna4;

// ----------------------------------------------------------------------------
// Per-dtype traits: type aliases for the operand vector, the value fed to
// mfma_4x4x4_16b, the LDS access unit, and the swizzle layout, plus the
// to_mfma_operand / zero_operand helpers that absorb the fp32 -> bf16-pair
// split for tf32 while remaining identity for fp16/bf16. Everything is
// __forceinline__ so the SASS for fp16/bf16 stays equivalent to the original
// hand-written `*(const operand_t*)lds_ptr` reads.
// ----------------------------------------------------------------------------

template <DataType DT>
struct GroupedDataTraits;

template <>
struct GroupedDataTraits<DataType::fp16>
{
    using element_t      = fp16_t;
    using operand_t      = fp16x4_t;
    using mfma_operand_t = fp16x4_t;
    using lds_unit_t     = uint2;
    template <int C>
    using Sw                             = SwizzleT<C>;
    static constexpr int CH_PER_UINT4    = 8;
    static constexpr bool dgrad_use_tr16 = true;
    static constexpr bool needs_lds_pack = true;
    static __device__ __forceinline__ mfma_operand_t to_mfma_operand(operand_t raw) { return raw; }
    static __device__ __forceinline__ mfma_operand_t zero_operand()
    {
        return mfma_operand_t{0, 0, 0, 0};
    }
};

template <>
struct GroupedDataTraits<DataType::bf16>
{
    using element_t      = bf16_t;
    using operand_t      = bf16x4_t;
    using mfma_operand_t = bf16x4_t;
    using lds_unit_t     = uint2;
    template <int C>
    using Sw                             = SwizzleT<C>;
    static constexpr int CH_PER_UINT4    = 8;
    static constexpr bool dgrad_use_tr16 = true;
    static constexpr bool needs_lds_pack = true;
    static __device__ __forceinline__ mfma_operand_t to_mfma_operand(operand_t raw) { return raw; }
    static __device__ __forceinline__ mfma_operand_t zero_operand()
    {
        return mfma_operand_t{0, 0, 0, 0};
    }
};

template <>
struct GroupedDataTraits<DataType::tf32>
{
    using element_t      = fp32_t;
    using operand_t      = fp32x4_t;
    using mfma_operand_t = bf16_pair_x4;
    using lds_unit_t     = uint4;
    template <int C>
    using Sw                             = SwizzleT_fp32<C>;
    static constexpr int CH_PER_UINT4    = 4;
    static constexpr bool dgrad_use_tr16 = false;
    static constexpr bool needs_lds_pack = false;
    // The pair feeds the _1k bf16 MFMA's int16x4 operands directly; see bf16_split_mode.
    static __device__ __forceinline__ mfma_operand_t to_mfma_operand(operand_t raw)
    {
        return fp32xN_to_bf16_pair<4, bf16_split_mode::reconvert>(raw);
    }
    static __device__ __forceinline__ mfma_operand_t zero_operand() { return mfma_operand_t{}; }
};


// Builds block-diagonal 4-channel MFMA weight operands from 2-channel-per-group weights in LDS.
//
// The weights of one depth tap are staged as [k][kh × kw][2].
// With h = (k mod 4) / 2, filter k reads, within its 4-channel group, channels 2h and 2h + 1.
// Fprop operands hold the 4 channels of one filter, dgrad operands the 4 filters of one channel.
template <Config cfg, class Traits>
__device__ __forceinline__ void read_two_channel_weights(const uint4* lds,
                                                         int lane,
                                                         int wave_c64,
                                                         typename Traits::mfma_operand_t* regs)
{
    using element_t     = typename Traits::element_t;
    using operand_t     = typename Traits::operand_t;
    using OperandLayout = MatrixLayout<4, 4, 16, element_t>;
    constexpr int KHW   = cfg.kh * cfg.kw;

    const auto* w      = reinterpret_cast<const element_t*>(lds);
    const int lane_m   = OperandLayout::outer(lane);
    const int h        = lane_m / 2;
    const int group_k0 = wave_c64 * 64 + OperandLayout::batch(lane) * GROUP_SIZE;
    const element_t z{};
#pragma unroll
    for(int khw = 0; khw < KHW; khw++)
    {
        element_t a, b;
        if constexpr(cfg.direction == Direction::Dgrad)
        {
            const int k = group_k0 + 2 * h;
            a           = w[(k * KHW + khw) * 2 + lane_m % 2];
            b           = w[((k + 1) * KHW + khw) * 2 + lane_m % 2];
        }
        else
        {
            const int k = group_k0 + lane_m;
            a           = w[(k * KHW + khw) * 2];
            b           = w[(k * KHW + khw) * 2 + 1];
        }
        regs[khw] = Traits::to_mfma_operand(h == 0 ? operand_t{a, b, z, z} : operand_t{z, z, a, b});
    }
}

template <Config cfg, DataType DT>
__device__ void conv2d_grouped_4c_cdna4_nhwc_impl(const ToType<DT>* __restrict__ in,
                                                  const ToType<DT>* __restrict__ wei,
                                                  double alpha,
                                                  double beta,
                                                  ToType<DT>* __restrict__ out,
                                                  int N,
                                                  int groups,
                                                  int c_per_group,
                                                  int k_per_group,
                                                  int hi,
                                                  int wi,
                                                  int ho,
                                                  int wo,
                                                  int fy,
                                                  int fx,
                                                  int sy,
                                                  int sx,
                                                  int dy,
                                                  int dx,
                                                  int py,
                                                  int px,
                                                  DepthParams dp)
{
    using Traits         = GroupedDataTraits<DT>;
    using element_t      = typename Traits::element_t;
    using operand_t      = typename Traits::operand_t;
    using mfma_operand_t = typename Traits::mfma_operand_t;
    using lds_unit_t     = typename Traits::lds_unit_t;
    using Sw             = typename Traits::template Sw<cfg.block_c()>;

    // We will use the 4x4x4 matrix, batch size 16 matrix multiply instruction.
    constexpr int MFMA_M     = 4;
    constexpr int MFMA_K     = 4;
    constexpr int MFMA_N     = 4;
    constexpr int MFMA_BATCH = 16;
    using OperandLayout      = MatrixLayout<MFMA_M, MFMA_K, MFMA_BATCH, element_t>;
    using ResultLayout       = MatrixLayout<MFMA_M, MFMA_N, MFMA_BATCH, float>;

    constexpr int GROUP_SIZE_4 = GROUP_SIZE / 4; // 1

    constexpr int BLOCK_W = cfg.block_w();

    // Channels carried per uint4 HBM transfer: 8 for fp16/bf16, 4 for tf32.
    constexpr int CH_PER_UINT4 = Traits::CH_PER_UINT4;
    // uint4 vectors per channels fiber.
    constexpr int BLOCK_C_UINT4 = cfg.block_c() / CH_PER_UINT4;

    // Output block width after subsampling for stride > 1.
    constexpr int OUTPUT_BLOCK_Q = cfg.block_q() / cfg.stride;

    // Vectors to store (output uint4 elements per workgroup).
    constexpr int STORE_VECS = OUTPUT_BLOCK_Q * BLOCK_C_UINT4;

    constexpr bool ONE_WAVE = cfg.block_size() == WAVE_SIZE;

    // The input ring has one LDS buffer per (row, depth tap) step.
    //
    // When kd >= 5 it has kd buffers, one per depth tap. A compile-time buffer index per step fixes
    // how many loads are outstanding at each s_waitcnt, so the vmcnt operand can be nonzero. The
    // ring runs all kd steps of every row. For a tap past taps.count, the step loads zeros and
    // skips the MFMAs.
    constexpr int NUM_INPUT_LDS_BUFFERS = cfg.kd >= 5 ? cfg.kd : cfg.kh * cfg.kd;
    // Number of steps whose input loads are in flight ahead of the step being computed.
    constexpr int PREFETCH = NUM_INPUT_LDS_BUFFERS - 1;
    static_assert((cfg.kh * cfg.kd) % NUM_INPUT_LDS_BUFFERS == 0);
    // The ring wait counts output stores only at kd == 1; at more depth taps, choosing the count
    // at run time costs more than the wait it avoids.
    constexpr bool COUNT_STORES = cfg.kd == 1;

    // Size of one input LDS buffer in uint4 units.
    constexpr int INPUT_LDS_BUFFER_UINT4 = BLOCK_C_UINT4 * BLOCK_W;

    // Same buffer size expressed in lds_unit_t units (uint2 for fp16/bf16,
    // uint4 for tf32). The main-loop read pointer indexes in this unit; the
    // pre-computed input_lds_offsets[] are also in this unit. The factor
    // LDS_UNIT_PER_UINT4 = sizeof(uint4) / sizeof(lds_unit_t) is 2 for the
    // fp16/bf16 path and 1 for tf32.
    constexpr int LDS_UNIT_PER_UINT4        = (int)(sizeof(uint4) / sizeof(lds_unit_t));
    constexpr int INPUT_LDS_BUFFER_LDS_UNIT = INPUT_LDS_BUFFER_UINT4 * LDS_UNIT_PER_UINT4;

    // Multi-pass HBM->LDS loading. Each thread issues one uint4 per pass.
    // fp16/bf16 always degenerates to LOAD_PASSES == 1 (block_size covers the
    // whole row); tf32 generally needs 2 passes because every uint4 holds only
    // 4 channels. With LOAD_PASSES being a constexpr loop bound the plain
    // for body is fully unrolled, matching the original inline single-pass
    // loader for fp16/bf16.
    constexpr int LOAD_PASSES = divup(INPUT_LDS_BUFFER_UINT4, cfg.block_size());

    // Size of LDS buffer for outputs (in uint4 units).
    constexpr int OUTPUT_LDS_BUFFER_UINT4 = BLOCK_C_UINT4 * OUTPUT_BLOCK_Q;

    // Size of LDS buffer for weight staging in uint4 units. The total weight
    // bytes are kh*kw * block_groups * GROUP_SIZE filters * GROUP_SIZE
    // channels * sizeof(element_t); divide by sizeof(uint4) = 16 to get uint4
    // count.
    constexpr int WEIGHT_LDS_UINT4 = cfg.kh * cfg.kw * cfg.block_groups() * GROUP_SIZE *
                                     GROUP_SIZE * (int)sizeof(element_t) / (int)sizeof(uint4);

    // LDS buffer for staging loads from global memory.
    __shared__ uint4 input_lds[NUM_INPUT_LDS_BUFFERS * INPUT_LDS_BUFFER_UINT4];

    // LDS buffer for weight staging (prologue) and output staging (main loop).
    __shared__ uint4 output_lds[maximum(WEIGHT_LDS_UINT4, OUTPUT_LDS_BUFFER_UINT4)];

    const int tid  = threadIdx.x;
    const int wave = tid / WAVE_SIZE;
    const int lane = tid % WAVE_SIZE;

    // Workgroup coordinates.
    const int block_q_n_idx   = blockIdx.x;
    const int block_n_mod_idx = block_q_n_idx % cfg.n_fold;
    const int block_q_idx     = block_q_n_idx / cfg.n_fold;
    const int block_group_idx = blockIdx.y;
    // Constant for a conv2d, which is one plane per image.
    const int d_in  = cfg.kd == 1 ? 1 : dp.d_in;
    const int d_out = cfg.kd == 1 ? 1 : dp.d_out;
    // Workgroups n_fold apart in x share an XCD, so a plane block spreads its planes across
    // XCDs. With fewer planes than n_fold, the spare slots take row bands of the planes.
    const int planes     = N * d_out;
    const bool fold_rows = planes < cfg.n_fold;
    const int h_split    = fold_rows ? cfg.n_fold / planes : 1;
    const int band       = fold_rows ? block_n_mod_idx / planes : 0;
    const int block_n_idx =
        fold_rows ? block_n_mod_idx - band * planes : blockIdx.z * cfg.n_fold + block_n_mod_idx;
    if(band >= h_split || block_n_idx >= planes)
        return;

    // block_n is the output plane; a conv3d reads the input planes in `taps`.
    const int block_n = block_n_idx;
    const int image_n = cfg.kd == 1 ? block_n : block_n / d_out;
    const int kd      = cfg.kd == 1 ? 1 : dp.kd;
    const auto taps   = live_depth_taps<cfg.kd, cfg.direction == Direction::Dgrad>(
        cfg.kd == 1 ? 0 : block_n % d_out, dp);
    const int block_q       = block_q_idx * cfg.block_q();
    const int block_group   = block_group_idx * cfg.block_groups();
    const int block_k       = block_group * GROUP_SIZE;
    const int block_c_uint4 = block_k / CH_PER_UINT4;

    // Base pointer for this batch image in NHWC layout (all in uint4 units).
    const int C       = groups * GROUP_SIZE;
    const int C_UINT4 = C / CH_PER_UINT4;

    const size_t offset_block = (size_t)image_n * d_in * hi * wi * C_UINT4;
    const size_t wi_stride    = (size_t)wi * C_UINT4;
    const size_t wo_stride    = (size_t)wo * C_UINT4;

    // For dilation > 1 the kernel iterates over the band's hi_eff virtual rows and loads only the
    // rows divisible by dilation.
    //
    // The band (see row_band.h) is a plane of its own: hi_eff, py_band and ho_band describe it, and
    // the input and output bases start at its first rows.
    const BandOutputs outs =
        band_outputs(band, h_split, hi, ho, py, cfg.kh, cfg.stride, cfg.dilation);
    if(outs.p_lo >= outs.p_hi)
        return;
    const auto [y_begin, hi_eff] = band_inputs(outs, hi, py, cfg.kh, cfg.dilation);
    const int p_lo               = outs.p_lo;
    const int p_hi               = outs.p_hi;
    const int py_band            = y_begin + py - p_lo;
    const int ho_band            = (p_hi - p_lo + cfg.stride - 1) / cfg.stride;

    // The descriptor spans the workgroup's image from the band's first row, or with per_row
    // each load's spans its row.
    const auto row_bytes = static_cast<uint32_t>(wi_stride * sizeof(uint4));
    const uint32_t oob = cfg.per_row ? row_bytes : (d_in * hi - y_begin / cfg.dilation) * row_bytes;
    const uint4* image_in = reinterpret_cast<const uint4*>(in) + offset_block +
                            (size_t)(y_begin / cfg.dilation) * wi_stride;
    constexpr int rsrc_data_format = 1 << 15;
    const auto image_rsrc =
        __builtin_amdgcn_make_buffer_rsrc(const_cast<uint4*>(image_in), 0, oob, rsrc_data_format);
    struct RowLoad
    {
        __amdgpu_buffer_rsrc_t rsrc;
        uint32_t offset;
    };
    auto row_load = [&](int row) -> RowLoad {
        if constexpr(cfg.per_row)
            return {__builtin_amdgcn_make_buffer_rsrc(
                        const_cast<uint4*>(image_in + (size_t)row * wi_stride),
                        0,
                        row_bytes,
                        rsrc_data_format),
                    0};
        else
            return {image_rsrc, row * row_bytes};
    };

    // For dilation > 1, compute the first compact column that maps to LDS col 0.
    int compact_base = 0;
    if constexpr(cfg.dilation > 1)
    {
        int ds = block_q - px; // dilated start position
        // ceil(ds / dilation): positive branch uses standard ceiling formula,
        // negative branch relies on C++ truncation-toward-zero giving ceiling.
        compact_base = (ds >= 0) ? (ds + cfg.dilation - 1) / cfg.dilation : ds / cfg.dilation;
    }

    // Pre-compute per-pass (col_p, c_uint4_p) and the global HBM voffset for
    // each load pass. Each pass writes at most one uint4 per thread; the OOB
    // sentinel oob makes buffer-load-lds return zero, which is the
    // natural SAME-padding behaviour.
    uint32_t input_voffset_base[LOAD_PASSES];
    bool load_active[LOAD_PASSES];
    bool load_nothing[LOAD_PASSES];
    int load_lds_slot[LOAD_PASSES];

    for(int p = 0; p < LOAD_PASSES; p++)
    {
        int j          = tid + p * cfg.block_size();
        load_active[p] = (j < INPUT_LDS_BUFFER_UINT4);
        // The async load takes the wave's LDS base in M0.
        load_lds_slot[p] = wave * WAVE_SIZE + p * cfg.block_size();
        if(load_active[p])
        {
            int col_p = Sw::x(j);
            // SwizzleT::c8 returns the 8-channel block index; SwizzleT_fp32::c4
            // returns the 4-channel block index. Both correspond to "the
            // channel-block index per uint4" for their dtype.
            int c_uint4_p;
            if constexpr(Traits::needs_lds_pack)
                c_uint4_p = Sw::c8(j);
            else
                c_uint4_p = Sw::c4(j);
            int gcol_p;
            if constexpr(cfg.dilation > 1)
                gcol_p = compact_base + col_p;
            else
                gcol_p = (block_q - px) + col_p;
            if(0 <= gcol_p && gcol_p < wi)
            {
                input_voffset_base[p] =
                    sizeof(uint4) * (gcol_p * C_UINT4 + block_c_uint4 + c_uint4_p);
            }
            else
            {
                input_voffset_base[p] = oob; // OOB -> hardware returns 0
            }
        }
        else
        {
            input_voffset_base[p] = oob;
        }

        // In a pass p > 0 where a wave has no LDS destination, the wave issues a load that writes
        // nothing. Every wave with an LDS destination in pass 0 then has LOAD_PASSES loads per
        // step, and one vmcnt wait count fits them.
        load_nothing[p] =
            p > 0 && wave * WAVE_SIZE + p * cfg.block_size() >= INPUT_LDS_BUFFER_UINT4;
    }

    //     W        = uint4_off / C_UINT4                     = gcol_p
    //     C_start  = (uint4_off mod C_UINT4) * CH_PER_UINT4  = (block_c_uint4 + c_uint4_p) *
    //     CH_PER_UINT4

    // Load weights from global memory through LDS into registers.
    // Global layout: wei[k][kh*kw] with GROUP_SIZE element_t per filter
    // position. The total byte count is block_k filters * kh*kw spatial *
    // GROUP_SIZE channels * sizeof(element_t); we load with uint4 strides.
    mfma_operand_t weights_reg[cfg.kd * cfg.kh * cfg.kw];
    // At 2 channels per group the weights hold half the elements; see read_two_channel_weights.
    const bool two_c       = c_per_group == 2;
    const int weight_c     = two_c ? 2 : GROUP_SIZE;
    const int weight_uint4 = two_c ? WEIGHT_LDS_UINT4 / 2 : WEIGHT_LDS_UINT4;
    auto weight_bytes =
        static_cast<size_t>(C) * kd * cfg.kh * cfg.kw * weight_c * sizeof(element_t);
    auto weight_rsrc = __builtin_amdgcn_make_buffer_rsrc(
        const_cast<element_t*>(wei), 0, weight_bytes, rsrc_data_format);
    uint32_t voffset_base = block_k * kd * cfg.kh * cfg.kw * weight_c * (uint32_t)sizeof(element_t);
    // A conv3d stages one depth tap at a time; a 4c tap slice is dword- but not uint4-aligned.
    auto load_weight_tap = [&](int tap) {
        if constexpr(cfg.kd == 1)
        {
            for(int j = tid; j < weight_uint4; j += cfg.block_size())
                __builtin_amdgcn_raw_ptr_buffer_load_lds(
                    weight_rsrc, &output_lds[j], 16, voffset_base + j * sizeof(uint4), 0, 0, 0);
        }
        else
        {
            constexpr int TAP_DWORDS = cfg.kh * cfg.kw * GROUP_SIZE * (int)sizeof(element_t) / 4;
            auto* lds_dwords         = reinterpret_cast<uint32_t*>(output_lds);
            auto load_dwords         = [&]<int TAP>() {
                for(int j = tid; j < weight_uint4 * 4; j += cfg.block_size())
                    bunnies::arch_cdna4::buffer_load_lds<4>::load(
                        weight_rsrc,
                        &lds_dwords[j],
                        voffset_base + weight_tap_offset<TAP, cfg.kd>(j, tap, kd) * 4,
                        0);
            };
            if(two_c)
                load_dwords.template operator()<TAP_DWORDS / 2>();
            else
                load_dwords.template operator()<TAP_DWORDS>();
        }
    };
    load_weight_tap(taps.tap[0]);

    // Load depth tap TAP of input row y into ring slot SLOT.
    //
    // Every call issues LOAD_PASSES loads; a tap past taps.count, a row at or past hi_eff or a row
    // between dilated rows loads from the out-of-bounds offset, which returns 0.
    auto issue_ring = [&]<int SLOT, int TAP>(int y) {
        const bool real =
            TAP < taps.count && y < hi_eff && (cfg.dilation == 1 || y % cfg.dilation == 0);
        const RowLoad row = row_load(taps.plane[TAP] * hi + y / cfg.dilation);
        issue_ring_row<LOAD_PASSES>(row.rsrc,
                                    input_lds + SLOT * INPUT_LDS_BUFFER_UINT4,
                                    real,
                                    row.offset,
                                    oob,
                                    load_active,
                                    load_nothing,
                                    load_lds_slot,
                                    input_voffset_base);
    };

    // Load the ring's first PREFETCH steps.
    if(taps.count > 0)
        static_for<PREFETCH>([&]<int J>() {
            issue_ring.template operator()<J % NUM_INPUT_LDS_BUFFERS, J % cfg.kd>(J / cfg.kd);
        });

    // Each wave computes 16 groups of channels and 4 columns of the output tensor.
    auto wave_c64 = wave % cfg.waves_c64;
    auto wave_q4  = wave / cfg.waves_c64;

    // Map lanes to MFMA matrix coordinates, incorporating the wave's Q offset.
    const int thread_q   = wave_q4 * WARP_Q + ResultLayout::outer(lane);
    const int lane_c4    = ResultLayout::inner(lane) / 4;
    const int lane_batch = ResultLayout::batch(lane);

    // Map threads to output addresses for transferring through LDS to global memory.
    // Each lane writes one uint4 (4 output channels). Sw::offset_uint4 has a
    // consistent meaning across both swizzle classes: its second argument is
    // the channel-block index per uint4.
    const bool store_active      = (tid < STORE_VECS);
    const uint4* load_output_lds = nullptr;
    uint4* store_output_global   = nullptr;
    if(store_active)
    {
        const int c_uint4 = tid % BLOCK_C_UINT4;
        const int col     = tid / BLOCK_C_UINT4;
        if constexpr(cfg.stride == 2)
        {
            const int q_out = (block_q / 2) + col;
            load_output_lds = &output_lds[Sw::offset_uint4(col, c_uint4)];
            if(q_out < wo)
            {
                const int K_UINT4   = C / CH_PER_UINT4;
                store_output_global = reinterpret_cast<uint4*>(out) +
                                      ((size_t)block_n * ho + p_lo / cfg.stride) * wo * K_UINT4 +
                                      (size_t)q_out * K_UINT4 + block_c_uint4 + c_uint4;
            }
        }
        else
        {
            const int q     = block_q + col;
            load_output_lds = &output_lds[Sw::offset_uint4(col, c_uint4)];
            if(q < wo)
            {
                const int K_UINT4   = C / CH_PER_UINT4;
                store_output_global = reinterpret_cast<uint4*>(out) +
                                      ((size_t)block_n * ho + p_lo / cfg.stride) * wo * K_UINT4 +
                                      (size_t)q * K_UINT4 + block_c_uint4 + c_uint4;
            }
        }
    }

    static_for<cfg.kd>([&]<int J>() {
        if constexpr(J > 0)
        {
            sync_before_lds_dma<ONE_WAVE>();
            load_weight_tap(taps.tap[J]);
        }
        // Wait for the weight tap and the ring's first PREFETCH steps before reading LDS.
        wait_vmcnt<0>();
        __syncthreads();

        if(two_c)
        {
            read_two_channel_weights<cfg, Traits>(
                output_lds, lane, wave_c64, &weights_reg[J * cfg.kh * cfg.kw]);
        }
        else if constexpr(cfg.direction == Direction::Dgrad)
        {
            if constexpr(Traits::dgrad_use_tr16)
            {
                // fp16/bf16 path: ds_read_tr16_b64 performs the (k <-> c)
                // transpose in hardware. Each lane reads one int16x4 per
                // filter position, bit-casts to operand_t and folds through
                // Traits::to_mfma_operand (identity for fp16/bf16, so this is
                // a zero-cost wrapper).
                using TransposeLayout = TransposeLDSLayout<4, 4, 16>;
                const int tr_batch    = TransposeLayout::batch(lane);
                const int tr_row      = TransposeLayout::row(lane);
                int filter_local      = wave_c64 * 64 + tr_batch * GROUP_SIZE + tr_row;
                auto* weight_lds      = reinterpret_cast<element_t*>(output_lds);
                const int khw_stride  = GROUP_SIZE; // 4 element_t per filter position

#pragma unroll
                for(int khw = 0; khw < cfg.kh * cfg.kw; khw++)
                {
                    auto* addr = reinterpret_cast<int16x4_t*>(
                        &weight_lds[filter_local * cfg.kh * cfg.kw * khw_stride +
                                    khw * khw_stride]);
                    int16x4_t r = __builtin_amdgcn_ds_read_tr16_b64_v4i16(addr);
                    weights_reg[J * cfg.kh * cfg.kw + khw] =
                        Traits::to_mfma_operand(__builtin_bit_cast(operand_t, r));
                }
            }
            else
            {
                // tf32 path: 32-bit fp32 has no ds_read_tr* builtin, so we do a
                // software (k <-> c) transpose with 4 scalar fp32 reads per
                // filter position (4 reads * 9 khw = 36 ds_read_b32 per lane,
                // all amortised over the full main loop). The 180-degree
                // filter rotation required by dgrad is applied at the MFMA
                // call site below, so weights_reg is loaded in natural
                // (r = khw/kw, s = khw%kw) order to share the layout with
                // fprop.
                const int lane_c_target = OperandLayout::outer(lane);
                const int lane_b        = OperandLayout::batch(lane);
                const int k_base_local  = wave_c64 * 64 + lane_b * GROUP_SIZE;
                auto* weight_lds_f      = reinterpret_cast<const float*>(output_lds);

#pragma unroll
                for(int khw = 0; khw < cfg.kh * cfg.kw; khw++)
                {
                    fp32x4_t v;
                    for(int kk = 0; kk < 4; kk++)
                    {
                        v[kk] = weight_lds_f[((k_base_local + kk) * cfg.kh * cfg.kw + khw) *
                                                 GROUP_SIZE +
                                             lane_c_target];
                    }
                    weights_reg[J * cfg.kh * cfg.kw + khw] = Traits::to_mfma_operand(v);
                }
            }
        }
        else
        {
            // Fprop: linear weight read in MFMA operand layout.
            auto lane_k      = OperandLayout::outer(lane);
            auto lane_b      = OperandLayout::batch(lane);
            int filter_local = wave_c64 * 64 + lane_b * GROUP_SIZE + lane_k;
            auto* weight_lds = reinterpret_cast<const lds_unit_t*>(output_lds);
#pragma unroll
            for(int khw = 0; khw < cfg.kh * cfg.kw; khw++)
            {
                auto* lds_ptr = &weight_lds[filter_local * cfg.kh * cfg.kw + khw];
                weights_reg[J * cfg.kh * cfg.kw + khw] =
                    Traits::to_mfma_operand(*(const operand_t*)lds_ptr);
            }
        }
    });

    // Pre-compute the kw input LDS offsets (in lds_unit_t units) for this thread.
    // lane_q, wave_group, and lane_c4 are constant per thread; hoisting avoids
    // recomputing the swizzle (which contains %) inside the hot loop.
    //
    // SwizzleT::offset_uint2 returns a uint2 offset and SwizzleT_fp32::offset_uint4
    // returns a uint4 offset; the two are the natural read unit of their dtype
    // (8 vs 16 bytes per lane). A single `if constexpr` lambda picks the right
    // function once per thread.
    auto input_lds_offset_fn = [](int x, int c4) constexpr -> int {
        if constexpr(Traits::needs_lds_pack)
            return Sw::offset_uint2(x, c4);
        else
            return Sw::offset_uint4(x, c4);
    };

    int input_lds_offsets[cfg.kw];
    bool input_lds_mask[cfg.kw];
    static_for<cfg.kw>([&]<int S>() {
        if constexpr(cfg.dilation > 1)
        {
            int dilated_global = (block_q - px) + thread_q + S;
            bool is_real       = (dilated_global % cfg.dilation == 0);
            int lds_col        = is_real ? (dilated_global / cfg.dilation - compact_base) : 0;
            input_lds_offsets[S] =
                input_lds_offset_fn(lds_col, wave_c64 * 16 + lane_batch * GROUP_SIZE_4 + lane_c4);
            input_lds_mask[S] = is_real;
        }
        else
        {
            //         offset = SwizzleT<64>::offset_uint2(lane%4 + S, lane/4)
            //               = (lane%4+S)·16 + ((lane%4+S+(lane/4)/2)%8)·2 + (lane/ 4)%2
            input_lds_offsets[S] = input_lds_offset_fn(
                thread_q + S, wave_c64 * 16 + lane_batch * GROUP_SIZE_4 + lane_c4);
            input_lds_mask[S] = true;
        }
    });

    // Pre-compute the output LDS swizzle offset (thread-constant).
    //       baseline (stride=1): output_lds_offset = SwizzleT::offset_uint2(thread_q,
    int output_lds_offset;
    bool output_lane_active;
    if constexpr(cfg.stride == 2)
    {
        output_lane_active = (thread_q % 2 == 0);
        output_lds_offset =
            input_lds_offset_fn(thread_q / 2, wave_c64 * 16 + lane_batch * GROUP_SIZE_4 + lane_c4);
    }
    else
    {
        output_lane_active = true;
        output_lds_offset =
            input_lds_offset_fn(thread_q, wave_c64 * 16 + lane_batch * GROUP_SIZE_4 + lane_c4);
    }

    // Circular buffer of accumulators.
    constexpr auto Zero = fp32x4_t{0.f, 0.f, 0.f, 0.f};
    fp32x4_t acc[cfg.kh];
    for(int i = 0; i < cfg.kh; i++)
        acc[i] = Zero;

    InputRingWait<PREFETCH, LOAD_PASSES, COUNT_STORES> ring_wait(store_output_global != nullptr);

    // Flush one accumulator slot to global memory via the LDS staging area.
    //   1. Convert fp32x4 -> narrow element_t and write to output_lds
    //      (fp16/bf16 path); or store as raw uint4 (tf32 path).
    //   2. A barrier to commit the LDS staging area.
    //   3. Coalesced HBM store via *load_output_lds.
    //
    // `slot` is the accumulator value to flush (caller takes care of how
    // to obtain it -- direct acc[P_FLUSH] in main/remainder loops, or via
    // dispatch<cfg.kh>(p_idx) in the tail loop where the slot index is
    // runtime). `p_out` is the "stride=1 P-coordinate"; the lambda divides
    // by stride internally for stride==2.
    //
    // PRECONDITION: p_out, cfg.stride, ho are workgroup-uniform, so the
    // OOB return and the barrier of step 2 stay convergent across the
    // workgroup. All current callers satisfy this (p_out is derived from
    // y_base/y_rem_base + Y_LOCAL + py - kh + 1, all uniform).
    //
    // NOTE: The acc slot is NOT cleared here -- main/remainder callers must
    // do `acc[P_FLUSH] = Zero;` after this call (the clear has to run even
    // when the OOB guard skips the flush so the next ring slot is fresh).
    // The tail caller pre-clears inside its dispatch lambda.
    auto flush_p = [&](fp32x4_t slot, int p_out) {
        // Stride-dependent OOB guard. Each instantiation keeps only one
        // branch after if-constexpr fold.
        if constexpr(cfg.stride == 2)
        {
            if(!(p_out >= 0 && (p_out % 2) == 0 && (p_out / 2) < ho_band))
                return;
        }
        else
        {
            if(!(p_out >= 0 && p_out < ho_band))
                return;
        }

        // Stage to LDS. fp16/bf16 packs fp32x4 -> narrow element_t; tf32's
        // accumulator is already uint4-sized so it stores directly.
        if constexpr(Traits::needs_lds_pack)
        {
            auto out_reg           = packed_convert<element_t>(slot);
            auto* store_output_lds = reinterpret_cast<lds_unit_t*>(output_lds);
            if constexpr(cfg.stride == 2)
            {
                // Only even-thread_q lanes carry valid data for stride=2.
                if(output_lane_active)
                    store_output_lds[output_lds_offset] =
                        *reinterpret_cast<const lds_unit_t*>(&out_reg);
            }
            else
            {
                store_output_lds[output_lds_offset] =
                    *reinterpret_cast<const lds_unit_t*>(&out_reg);
            }
        }
        else
        {
            if constexpr(cfg.stride == 2)
            {
                if(output_lane_active)
                    output_lds[output_lds_offset] = *reinterpret_cast<const uint4*>(&slot);
            }
            else
            {
                output_lds[output_lds_offset] = *reinterpret_cast<const uint4*>(&slot);
            }
        }

        // lds_barrier and __syncthreads would wait vmcnt(0), draining the input loads in flight.
        bunnies::arch_cdna4::s_wait_lgkmcnt<0>();
        __builtin_amdgcn_s_barrier();

        // Coalesced HBM write. wo_row maps stride=1 p_out back to the real
        // HO coordinate (divide by 2 for stride=2).
        if(store_output_global)
        {
            const int wo_row = (cfg.stride == 2) ? (p_out / 2) : p_out;
            __builtin_nontemporal_store(
                std::bit_cast<bunnies::uint32x4>(*load_output_lds),
                reinterpret_cast<bunnies::uint32x4*>(&store_output_global[wo_row * wo_stride]));
        }
        ring_wait.stored();
    };

    // Begin step K = Y_LOCAL * kd + T of the kh rows starting at y_first.
    //
    // Waits for its input row, then loads step K + PREFETCH's row. Returns false when tap T is past
    // taps.count, and the step computes nothing.
    auto begin_step = [&]<int K, int T>(int y_first) -> bool {
        if(taps.count == 0)
            return false;
        ring_wait.wait_and_barrier();
        constexpr int KN = K + PREFETCH;
        issue_ring.template operator()<KN % NUM_INPUT_LDS_BUFFERS, KN % cfg.kd>(y_first +
                                                                                KN / cfg.kd);
        return T < taps.count;
    };

    // Main loop iterates over input rows (dilated rows for dilation > 1).
    for(int y_base = 0; y_base + cfg.kh <= hi_eff; y_base += cfg.kh)
    {
        // Inner loop unrolls the main loop by a factor of kh, the number of filter rows.
        // static_for makes the loop indices compile-time constants.

        static_for<cfg.kh>([&]<int Y_LOCAL>() {
            int y = y_base + Y_LOCAL;
            static_for<cfg.kd>([&]<int T>() {
                constexpr int K = Y_LOCAL * cfg.kd + T;
                if(!begin_step.template operator()<K, T>(y_base))
                    return;
                constexpr int buf = K % NUM_INPUT_LDS_BUFFERS;

                static_for<cfg.kw>([&]<int S>() {
                    const lds_unit_t* lds_ptr = reinterpret_cast<const lds_unit_t*>(input_lds) +
                                                buf * INPUT_LDS_BUFFER_LDS_UNIT +
                                                input_lds_offsets[S];
                    auto input_reg = Traits::to_mfma_operand(*(const operand_t*)lds_ptr);

                    if constexpr(cfg.dilation > 1)
                    {
                        bool row_is_real = (y % cfg.dilation == 0);
                        if(!row_is_real || !input_lds_mask[S])
                            input_reg = Traits::zero_operand();
                    }

                    static_for<cfg.kh>([&]<int R>() {
                        // Compute the position of the output row in the circular buffer of
                        // accumulators. This is a constexpr because of the Y_LOCAL and R
                        // are compile-time constants. Therefore acc[p_idx] compiles to a
                        // register address.
                        constexpr int p_idx = (Y_LOCAL - R + cfg.kh) % cfg.kh;
                        if constexpr(cfg.direction == Direction::Dgrad)
                            acc[p_idx] = mfma_4x4x4_16b(
                                weights_reg[T * cfg.kh * cfg.kw + (cfg.kh - 1 - R) * cfg.kw +
                                            (cfg.kw - 1 - S)],
                                input_reg,
                                acc[p_idx]);
                        else
                            acc[p_idx] =
                                mfma_4x4x4_16b(weights_reg[T * cfg.kh * cfg.kw + R * cfg.kw + S],
                                               input_reg,
                                               acc[p_idx]);
                    });
                });
            });
            // With no live tap nothing above synced, and flush_p reuses the output LDS.
            if(cfg.kd > 1 && taps.count == 0)
                __syncthreads();

            constexpr int P_FLUSH = (Y_LOCAL + 1) % cfg.kh;
            int p_out             = y + py_band - (cfg.kh - 1);
            flush_p(acc[P_FLUSH], p_out);
            acc[P_FLUSH] = Zero;
        });
    }

    // Remainder: the hi_eff % kh leftover rows share the same structure as the main
    // loop — y_base is a multiple of kh so Y_LOCAL = y % kh, giving constexpr P.
    {
        int y_rem_base = (hi_eff / cfg.kh) * cfg.kh;
        static_for<cfg.kh>([&]<int Y_LOCAL>() {
            if(Y_LOCAL >= hi_eff % cfg.kh)
                return;
            int y = y_rem_base + Y_LOCAL;
            static_for<cfg.kd>([&]<int T>() {
                constexpr int K = Y_LOCAL * cfg.kd + T;
                if(!begin_step.template operator()<K, T>(y_rem_base))
                    return;
                constexpr int buf = K % NUM_INPUT_LDS_BUFFERS;

                static_for<cfg.kw>([&]<int S>() {
                    const lds_unit_t* lds_ptr = reinterpret_cast<const lds_unit_t*>(input_lds) +
                                                buf * INPUT_LDS_BUFFER_LDS_UNIT +
                                                input_lds_offsets[S];
                    auto input_reg = Traits::to_mfma_operand(*(const operand_t*)lds_ptr);

                    if constexpr(cfg.dilation > 1)
                    {
                        bool row_is_real = (y % cfg.dilation == 0);
                        if(!row_is_real || !input_lds_mask[S])
                            input_reg = Traits::zero_operand();
                    }

                    static_for<cfg.kh>([&]<int R>() {
                        constexpr int p_idx = (Y_LOCAL - R + cfg.kh) % cfg.kh;
                        if constexpr(cfg.direction == Direction::Dgrad)
                            acc[p_idx] = mfma_4x4x4_16b(
                                weights_reg[T * cfg.kh * cfg.kw + (cfg.kh - 1 - R) * cfg.kw +
                                            (cfg.kw - 1 - S)],
                                input_reg,
                                acc[p_idx]);
                        else
                            acc[p_idx] =
                                mfma_4x4x4_16b(weights_reg[T * cfg.kh * cfg.kw + R * cfg.kw + S],
                                               input_reg,
                                               acc[p_idx]);
                    });
                });
            });
            // With no live tap nothing above synced, and flush_p reuses the output LDS.
            if(cfg.kd > 1 && taps.count == 0)
                __syncthreads();

            constexpr int P_FLUSH = (Y_LOCAL + 1) % cfg.kh;
            int p_out             = y + py_band - (cfg.kh - 1);
            flush_p(acc[P_FLUSH], p_out);
            acc[P_FLUSH] = Zero;
        });
    }

    // Wait for the ring's loads past the last row.
    //
    // An async LDS write must not land after the workgroup exits and another workgroup receives its
    // LDS.
    bunnies::arch_cdna4::s_wait_vmcnt<0>();

    // Flush output rows whose last input contribution (at filter row kh-1) would land at
    // y >= hi_eff (out of bounds). These rows were never flushed by the main/remainder loops.
    // An output row p_out is last touched at input row y = p_out + kh-1 - py; it needs
    // flushing when that y >= hi_eff, i.e. p_out >= hi_eff - kh + 1 + py.
    //
    // For stride=2 the loop iterates over stride-1 output rows and subsamples.
    {
        const int tail_end = ho_band * cfg.stride;
        for(int p_out = hi_eff - cfg.kh + 1 + py_band; p_out < tail_end; p_out++)
        {
            if constexpr(cfg.stride == 2)
            {
                if(p_out % 2 != 0 || p_out / 2 >= ho_band)
                    continue;
            }

            __syncthreads(); // separate prior LDS reads from this iteration's writes
            int p_idx = (p_out - py_band + cfg.kh) % cfg.kh;
            fp32x4_t slot;
            // Slot index is runtime here, so we use dispatch<cfg.kh> to recover
            // a constexpr P for the acc[] access and pre-clear in one step.
            dispatch<cfg.kh>(p_idx, [&]<int P>() {
                slot   = acc[P];
                acc[P] = Zero;
            });
            flush_p(slot, p_out);
        }
    }
}

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
template <Config cfg, DataType DT>
// A conv3d tile holds kd taps of weights; let small workgroups claim the registers.
__global__
__launch_bounds__(cfg.kd == 1 ? 1024 : cfg.block_size()) void conv2d_grouped_4c_nhwc_cdna4(
    const ToType<DT>* __restrict__ in,
    const ToType<DT>* __restrict__ wei,
    double alpha,
    double beta,
    ToType<DT>* __restrict__ out,
    int N,
    int groups,
    int c_per_group,
    int k_per_group,
    int hi,
    int wi,
    int ho,
    int wo,
    int fy,
    int fx,
    int sy,
    int sx,
    int dy,
    int dx,
    int py,
    int px,
    DepthParams dp)
{
    conv2d_grouped_4c_cdna4_nhwc_impl<cfg, DT>(in,
                                               wei,
                                               alpha,
                                               beta,
                                               out,
                                               N,
                                               groups,
                                               c_per_group,
                                               k_per_group,
                                               hi,
                                               wi,
                                               ho,
                                               wo,
                                               fy,
                                               fx,
                                               sy,
                                               sx,
                                               dy,
                                               dx,
                                               py,
                                               px,
                                               dp);
}

// tf32 doubles the weight registers; these tiles would spill them to scratch.
constexpr bool tf32_fits(const Config& cfg)
{
    return cfg.kd == 1 || cfg.block_size() < 1024;
}

template <Config cfg>
void launch_impl(const LaunchParams& lp,
                 const Device&,
                 const ConvParams& par,
                 const void* in,
                 const void* wei,
                 void* out,
                 void* /*workspace*/,
                 hipStream_t stream)
{
    auto typed_launch = [&]<DataType DT>() {
        using dtype = ToType<DT>;
        auto view   = SizeView<cfg.direction>(par);
        conv2d_grouped_4c_nhwc_cdna4<cfg, DT>
            <<<lp.grid, lp.block_size, lp.dynamic_shared_bytes, stream>>>(
                static_cast<const dtype*>(in),
                static_cast<const dtype*>(wei),
                1.0,
                0.0,
                static_cast<dtype*>(out),
                par.n,
                groups_of_4(par),
                par.channels_per_group(),
                par.filters_per_group(),
                view.h(),
                view.w(),
                view.p(),
                view.q(),
                par.kh,
                par.kw,
                par.stride_h,
                par.stride_w,
                par.dilation_h,
                par.dilation_w,
                view.pad_h(),
                view.pad_w(),
                DepthParams::of(par));
    };
    dispatch_input_type<tf32_fits(cfg)>(par.input_type, typed_launch);
}

// The kernel launch_impl<cfg> launches on `par`.
template <Config cfg>
KernelHandles kernel_handles(const Device&, const ConvParams& par)
{
    KernelHandles handles;
    dispatch_input_type<tf32_fits(cfg)>(par.input_type, [&]<DataType DT>() {
        handles.main = kernel_handle(conv2d_grouped_4c_nhwc_cdna4<cfg, DT>);
    });
    return handles;
}

class Grouped_4C_ConvKernel : public GroupedConvKernel
{
public:
    constexpr Grouped_4C_ConvKernel(const Config& cfg, LaunchFn launch_fn)
        : GroupedConvKernel(launch_fn)
        , cfg_(cfg)
    {
    }

    bool is_valid_config(const Device& dev, const ConvParams& par) const override
    {
        if(par.direction != cfg_.direction)
            return false;
        if(depth_tap_capacity(par) != cfg_.kd)
            return false;
        if(cfg_.per_row != grouped_image_past_2gib(par))
            return false;
        if(par.input_type == DataType::tf32 && !tf32_fits(cfg_))
            return false;

        if(cfg_.direction == Direction::Dgrad)
        {
            // Dgrad swaps stride <-> dilation relative to forward params
            if(par.dilation_h != cfg_.stride || par.dilation_w != cfg_.stride)
                return false;
            if(par.stride_h != cfg_.dilation || par.stride_w != cfg_.dilation)
                return false;
        }
        else
        {
            if(par.stride_h != cfg_.stride || par.stride_w != cfg_.stride)
                return false;
            if(par.dilation_h != cfg_.dilation || par.dilation_w != cfg_.dilation)
                return false;
        }

        if((groups_of_4(par) % cfg_.block_groups()) != 0)
            return false;

        const int out_q          = (par.direction == Direction::Dgrad) ? par.w : par.q;
        const int output_block_q = cfg_.block_q() / cfg_.stride;
        if(out_q < output_block_q && cfg_.waves_q4 > 1)
            return false;

        if(!grid_fits(get_launch_params(dev, par)))
            return false;
        return true;
    }

    LaunchParams get_launch_params(const Device& /*dev*/, const ConvParams& par) const override
    {
        // Compute the grid size.
        // For Dgrad the output is the input gradient (width = par.w, not par.q).
        const int out_q          = (cfg_.direction == Direction::Dgrad) ? par.w : par.q;
        const int output_block_q = cfg_.block_q() / cfg_.stride;
        auto blocks_w            = divup(out_q, output_block_q);
        auto blocks_w_n          = blocks_w * cfg_.n_fold;
        auto blocks_c            = divup(par.c, cfg_.block_c());
        const int64_t images =
            int64_t(par.n) * (cfg_.direction == Direction::Dgrad ? par.d : par.e);
        const unsigned blocks_n_fold = grid_extent((images + cfg_.n_fold - 1) / cfg_.n_fold);

        LaunchParams launch;
        launch.grid       = dim3(blocks_w_n, blocks_c, blocks_n_fold);
        launch.block_size = dim3(cfg_.block_size(), 1, 1);
        return launch;
    }
    // Each wave issues kh * kw MFMA 4×4×4 (batch 16) per input row and live depth tap, on the
    // zero rows of an upsampled dY too.
    LaunchCost get_launch_cost(const Device& dev, const ConvParams& par) const override
    {
        return grouped_launch_cost(par,
                                   get_launch_params(dev, par),
                                   cfg_,
                                   {.mfma              = MFMA_4X4X4_BATCH16,
                                    .wave_row_mfmas    = cfg_.kh * cfg_.kw,
                                    .mfma_on_zero_rows = true,
                                    .waves             = cfg_.num_waves(),
                                    .block_q           = cfg_.block_q(),
                                    .group_size        = par.channels_per_group(),
                                    .load_cols         = cfg_.block_w()},
                                   resources_of(launched_kernels(dev, par).main),
                                   dev.cu_count);
    }
    bool supports_dims(int dims) const override { return dims == 2 || dims == 3; }
    KVDescriptor config_descriptor() const override { return config_fields(cfg_); }

protected:
    int group_channels() const override { return 4; }
    bool supports_two_channels() const override { return true; }

private:
    const Config& cfg_;
};


} // namespace hipconv::cdna4::grouped_4c
