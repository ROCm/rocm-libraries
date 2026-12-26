#include "config.hpp"
#include "config_table.hpp"
#include "config_desc.hpp"

// CDNA4 grouped convolution kernel, 32 channels per group (wave-pair model).
//
// This unified TU subsumes the original grouped_32c (fp16/bf16) and
// grouped_32c_tf32 (Phase 1) variants behind a single GroupedDataTraits<DT>
// abstraction (mirroring grouped_16c.cpp / grouped_4c.cpp). The kernel body
// is parameterised by DataType DT; fp16, bf16 and tf32 share the same control
// flow with two structural `if constexpr` branches:
//   1) Dgrad weight prologue: fp16/bf16 use two ds_read_tr16_b64 calls per
//      filter tap to stitch a 16x32 fragment via hardware (k <-> c) transpose;
//      tf32 has no ds_read_tr32 builtin and uses 8 scalar fp32 reads per
//      filter tap per lane (= 72 ds_read_b32 over kh*kw=9 taps in the
//      prologue) to perform the same transpose in software.
//   2) Output flush stage: fp16/bf16 pack fp32x4 to element_t via
//      packed_convert and store one uint2 per lane; tf32 keeps the fp32x4
//      accumulator and stores it as raw uint4.
//
// TF32 (simulated) follows the same caller-side bf16-pair pre-split contract
// used in grouped_4c.cpp / grouped_16c.cpp: the input main loop calls
// fp32xN_to_bf16_pair once per (Y_LOCAL, S) tap so the inner R loop can call
// mfma_16x16x32(bf16_pair_x8, bf16_pair_x8, fp32x4_t) without re-splitting on
// every MFMA.

#include "direction_field.h"
#include "kv_descriptor.h"
#include "grouped_conv_kernel.h"
#include "matrix_layout.h"
#include "swizzle.h"
#include "detail.h"
#include "types.h"
#include "../mfma_dispatch.h"
#include "../depth_taps.h"
#include "../../input_type_dispatch.h"
#include "../launch_cost.h"
#include "../input_ring.h"
#include "../../bunnies_cdna4.hpp"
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

namespace hipconv::cdna4::grouped_32c
{

using namespace hipconv;
using namespace hipconv::cdna4;

// ----------------------------------------------------------------------------
// Per-dtype traits: type aliases for the 8-wide operand vector, the value fed
// to mfma_16x16x32, the LDS access unit for output staging, and the swizzle
// layout, plus the to_mfma_operand / zero_operand helpers that absorb the
// fp32 -> bf16-pair split for tf32 while remaining identity for fp16/bf16.
// ----------------------------------------------------------------------------

template <DataType DT>
struct GroupedDataTraits;

template <>
struct GroupedDataTraits<DataType::fp16>
{
    using element_t      = fp16_t;
    using operand_t      = fp16x8_t;
    using mfma_operand_t = fp16x8_t;
    using lds_unit_t     = uint2;
    template <int C>
    using Sw                             = SwizzleT<C>;
    static constexpr int CH_PER_UINT4    = 8;
    static constexpr bool dgrad_use_tr16 = true;
    static constexpr bool needs_lds_pack = true;
    static __device__ __forceinline__ mfma_operand_t to_mfma_operand(operand_t raw) { return raw; }
    static __device__ __forceinline__ mfma_operand_t zero_operand()
    {
        return mfma_operand_t{0, 0, 0, 0, 0, 0, 0, 0};
    }
};

template <>
struct GroupedDataTraits<DataType::bf16>
{
    using element_t      = bf16_t;
    using operand_t      = bf16x8_t;
    using mfma_operand_t = bf16x8_t;
    using lds_unit_t     = uint2;
    template <int C>
    using Sw                             = SwizzleT<C>;
    static constexpr int CH_PER_UINT4    = 8;
    static constexpr bool dgrad_use_tr16 = true;
    static constexpr bool needs_lds_pack = true;
    static __device__ __forceinline__ mfma_operand_t to_mfma_operand(operand_t raw) { return raw; }
    static __device__ __forceinline__ mfma_operand_t zero_operand()
    {
        return mfma_operand_t{
            bf16_t(0), bf16_t(0), bf16_t(0), bf16_t(0), bf16_t(0), bf16_t(0), bf16_t(0), bf16_t(0)};
    }
};

template <>
struct GroupedDataTraits<DataType::tf32>
{
    using element_t      = fp32_t;
    using operand_t      = fp32x8_t;
    using mfma_operand_t = bf16_pair_x8;
    using lds_unit_t     = uint4;
    template <int C>
    using Sw                             = SwizzleT_fp32<C>;
    static constexpr int CH_PER_UINT4    = 4;
    static constexpr bool dgrad_use_tr16 = false;
    static constexpr bool needs_lds_pack = false;
    static __device__ __forceinline__ mfma_operand_t to_mfma_operand(operand_t raw)
    {
        return fp32xN_to_bf16_pair(raw);
    }
    static __device__ __forceinline__ mfma_operand_t zero_operand() { return mfma_operand_t{}; }
};

template <Config cfg, DataType DT>
__device__ void conv2d_grouped_32c_cdna4_nhwc_impl(const ToType<DT>* __restrict__ in,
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
    // MFMA 16x16x32: operands are 8-element fragments per lane, result fp32x4.
    using OperandLayout = MatrixLayout<16, 32, 1, element_t>;
    using ResultLayout  = MatrixLayout<16, 16, 1, float>;
    using int16x4_t     = __attribute__((ext_vector_type(4))) short;
    using int16x8_t     = __attribute__((ext_vector_type(8))) short;

    // Channels per uint4 HBM/LDS transfer: 8 for fp16/bf16, 4 for tf32.
    constexpr int CH_PER_UINT4 = Traits::CH_PER_UINT4;
    // Number of uint4 slots per group along C (4 for fp16/bf16, 8 for tf32).
    constexpr int GROUP_UINT4 = GROUP_SIZE / CH_PER_UINT4;
    // Number of uint4 slots covered by one lane's K=8 fragment (1 for fp16/bf16,
    // 2 for tf32 because each fp32 takes twice the storage of a fp16/bf16
    // half).
    constexpr int UINT4_PER_LANE_FRAGMENT = 8 / CH_PER_UINT4;

    static_assert(sizeof(uint4) / sizeof(element_t) == CH_PER_UINT4,
                  "CH_PER_UINT4 must match element size");

    constexpr int BLOCK_W = cfg.block_w();

    // uint4 vectors per channels fiber.
    constexpr int BLOCK_C_UINT4 = cfg.block_c() / CH_PER_UINT4;

    // Each pair of waves processes one group of channels.
    constexpr int BLOCK_GROUPS = cfg.groups_per_wg;

    // Output block width after subsampling for stride > 1.
    constexpr int OUTPUT_BLOCK_Q = BLOCK_Q / cfg.stride;

    // Vectors to store (center only).
    constexpr int STORE_VECS = OUTPUT_BLOCK_Q * BLOCK_C_UINT4;

    // Input rows the ring keeps in flight ahead of the row being computed: the ring has a
    // buffer per step of a row triple (kh * kd), or per depth tap when that triple is long.
    //
    // Each step's slot is then a compile-time constant, so the backend can tell a refill
    // from the current step's LDS read; a runtime slot would drain vmcnt to 0 before every
    // read. The ring runs all kd steps of every row; a tap past taps.count loads nothing
    // and computes nothing.
    constexpr int NUM_INPUT_LDS_BUFFERS = cfg.kd >= 5 ? cfg.kd : cfg.kh * cfg.kd;
    constexpr int PREFETCH              = NUM_INPUT_LDS_BUFFERS - 1;
    static_assert((cfg.kh * cfg.kd) % NUM_INPUT_LDS_BUFFERS == 0);
    // The ring wait counts output stores only at kd == 1; at more depth taps, choosing the count
    // at run time costs more than the wait it avoids.
    constexpr bool COUNT_STORES = cfg.kd == 1;

    // Size of one input LDS buffer in uint4 units.
    constexpr int INPUT_LDS_BUFFER_UINT4 = BLOCK_C_UINT4 * BLOCK_W;

    // Size of LDS buffer for outputs (uint4 units).
    constexpr int OUTPUT_LDS_BUFFER_UINT4 = BLOCK_C_UINT4 * OUTPUT_BLOCK_Q;

    // A weight stage holds the groups whose weights are in LDS at once.
    //
    // It holds one group when a workgroup has more than 2 groups, so that LDS does not grow with
    // BLOCK_GROUPS. A (k_local, khw) row of weight LDS holds GROUP_SIZE element_t channels in
    // GROUP_UINT4 uint4 slots.
    constexpr int WEIGHT_STAGE_GROUPS = BLOCK_GROUPS <= 2 ? BLOCK_GROUPS : 1;
    constexpr int WEIGHT_STAGES       = BLOCK_GROUPS / WEIGHT_STAGE_GROUPS;
    constexpr int WEIGHT_LDS_SIZE_UINT4 =
        WEIGHT_STAGE_GROUPS * GROUP_SIZE * cfg.kh * cfg.kw * GROUP_UINT4;

    // Multi-pass HBM->LDS loading. Each thread issues one uint4 per pass.
    // fp16/bf16 always degenerates to LOAD_PASSES == 1; tf32 generally needs 2
    // passes because every uint4 holds only 4 channels.
    constexpr int LOAD_PASSES = (BLOCK_W * BLOCK_C_UINT4 + cfg.block_size() - 1) / cfg.block_size();

    // Unified LDS: large enough for either (input buffers + output) or (weight prologue).
    constexpr int IO_LDS_SIZE =
        NUM_INPUT_LDS_BUFFERS * INPUT_LDS_BUFFER_UINT4 + OUTPUT_LDS_BUFFER_UINT4;
    __shared__ uint4 lds_buf[maximum(WEIGHT_LDS_SIZE_UINT4, IO_LDS_SIZE)];
    uint4* input_lds  = lds_buf;
    uint4* output_lds = lds_buf + NUM_INPUT_LDS_BUFFERS * INPUT_LDS_BUFFER_UINT4;

    const int tid  = threadIdx.x;
    const int wave = bunnies::wave_id();
    const int lane = tid % WAVE_SIZE;

    // Each group is split across 2 waves.
    const int wave_group = wave / 2;
    const int wave_half  = wave % 2; // 0 = output channels 0-15, 1 = channels 16-31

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
    const int block_q       = block_q_idx * BLOCK_Q;
    const int block_group   = block_group_idx * BLOCK_GROUPS;
    const int block_k       = block_group * GROUP_SIZE;
    const int block_c_uint4 = block_group * GROUP_UINT4; // in uint4 units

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

    // Map threads to LDS input buffer addresses across LOAD_PASSES passes.
    bool load_active[LOAD_PASSES];
    bool load_nothing[LOAD_PASSES];
    int store_input_lds_pass[LOAD_PASSES];
    uint32_t input_voffset_pass[LOAD_PASSES];
    for(int p = 0; p < LOAD_PASSES; p++)
    {
        const int slot          = tid + p * cfg.block_size();
        load_active[p]          = (slot < BLOCK_W * BLOCK_C_UINT4);
        store_input_lds_pass[p] = wave * WAVE_SIZE + p * cfg.block_size();

        int col = Sw::x(slot);
        int c_uint4_p;
        if constexpr(Traits::needs_lds_pack)
            c_uint4_p = Sw::c8(slot);
        else
            c_uint4_p = Sw::c4(slot);
        int gcol_p;
        if constexpr(cfg.dilation > 1)
            gcol_p = compact_base + col;
        else
            gcol_p = (block_q - px) + col;
        if(load_active[p] && 0 <= gcol_p && gcol_p < wi)
        {
            input_voffset_pass[p] = sizeof(uint4) * (gcol_p * C_UINT4 + block_c_uint4 + c_uint4_p);
        }
        else
        {
            input_voffset_pass[p] = oob;
        }

        // In a pass p > 0 where a wave has no LDS destination, the wave issues a load that writes
        // nothing. Every wave with an LDS destination in pass 0 then has LOAD_PASSES loads per
        // step, and one vmcnt wait count fits them.
        load_nothing[p] =
            p > 0 && wave * WAVE_SIZE + p * cfg.block_size() >= BLOCK_W * BLOCK_C_UINT4;
    }

    // Load weights from global memory through LDS into registers.
    // weights_reg holds mfma_operand_t: fp16x8/bf16x8 for fp16/bf16 (identity),
    // bf16_pair_x8 for tf32 (caller-side fp32 -> bf16 pair split done in this
    // prologue so the K loop reuses the pre-split operands).
    mfma_operand_t weights_reg[cfg.kd * cfg.kh * cfg.kw];
    {
        auto weight_bytes = static_cast<size_t>(groups * GROUP_SIZE) * kd * cfg.kh * cfg.kw *
                            GROUP_SIZE * sizeof(element_t);
        auto weight_rsrc = __builtin_amdgcn_make_buffer_rsrc(
            const_cast<element_t*>(wei), 0, weight_bytes, rsrc_data_format);
        uint32_t voffset_base = block_k * kd * cfg.kh * cfg.kw * GROUP_SIZE * sizeof(element_t);

        // A conv3d stages one depth tap at a time, so LDS keeps its conv2d size.
        constexpr int TAP_UINT4 = cfg.kh * cfg.kw * GROUP_UINT4;
        // wave_group's index among the groups of its stage.
        const int stage_group = wave_group % WEIGHT_STAGE_GROUPS;
        static_for<cfg.kd * WEIGHT_STAGES>([&]<int JG>() {
            constexpr int J = JG / WEIGHT_STAGES;
            constexpr int G = JG % WEIGHT_STAGES;
            if constexpr(JG > 0)
                __syncthreads();
            for(int j = tid; j < WEIGHT_LDS_SIZE_UINT4; j += cfg.block_size())
            {
                __builtin_amdgcn_raw_ptr_buffer_load_lds(
                    weight_rsrc,
                    &lds_buf[j],
                    16,
                    voffset_base + weight_tap_offset<TAP_UINT4, cfg.kd>(
                                       G * WEIGHT_LDS_SIZE_UINT4 + j, taps.tap[J], kd) *
                                       sizeof(uint4),
                    0,
                    0,
                    0);
            }

            wait_vmcnt<0>();
            __syncthreads();

            if(wave_group / WEIGHT_STAGE_GROUPS != G)
                return;
            if constexpr(cfg.direction == Direction::Dgrad)
            {
                if constexpr(Traits::dgrad_use_tr16)
                {
                    // fp16/bf16 path: two ds_read_tr16_b64 calls per filter tap
                    // stitch a complete 16x32 MFMA B operand via hardware
                    // (k <-> c) transpose.
                    //
                    // LDS layout is [k_all][kh*kw][c] (straight copy from global).
                    // k_stride = kh * kw * GROUP_SIZE (in halves) between output
                    // channels.
                    const int k_stride = cfg.kh * cfg.kw * GROUP_SIZE;
                    auto* wei_grp_base =
                        reinterpret_cast<element_t*>(lds_buf) + stage_group * GROUP_SIZE * k_stride;

                    using TransposeLayout = TransposeLDSLayout<16, 32>;
                    const int k_0         = TransposeLayout::row(lane, 0);
                    const int k_1         = TransposeLayout::row(lane, 1);
                    const int c           = wave_half * 16 + TransposeLayout::col(lane);

#pragma unroll
                    for(int khw = 0; khw < cfg.kh * cfg.kw; khw++)
                    {
                        // Address in [k][kh*kw][c] layout: k * k_stride + khw * GROUP_SIZE + c
                        auto* addr0 = reinterpret_cast<int16x4_t*>(wei_grp_base + k_0 * k_stride +
                                                                   khw * GROUP_SIZE + c);
                        auto* addr1 = reinterpret_cast<int16x4_t*>(wei_grp_base + k_1 * k_stride +
                                                                   khw * GROUP_SIZE + c);

                        int16x4_t r0 = __builtin_amdgcn_ds_read_tr16_b64_v4i16(addr0);
                        int16x4_t r1 = __builtin_amdgcn_ds_read_tr16_b64_v4i16(addr1);

                        operand_t w_raw = __builtin_bit_cast(
                            operand_t,
                            (int16x8_t){r0[0], r0[1], r0[2], r0[3], r1[0], r1[1], r1[2], r1[3]});
                        weights_reg[J * cfg.kh * cfg.kw + khw] = Traits::to_mfma_operand(w_raw);
                    }
                }
                else
                {
                    // tf32 path: software (k <-> c) transpose. gfx950 has no
                    // ds_read_tr32 builtin so each lane reads 8 scalar fp32
                    // weights at the transposed (m, k) positions the MFMA A
                    // operand expects:
                    //   fragment[lane] = w[m=input_c=wave_half*16+lane%16,
                    //                      k=output_c=stage_group*32+(lane/16)*8..(lane/16)*8+7]
                    // for every (r, s) tap. Costs 8 ds_read_b32 per tap per lane
                    // (= 72 ds_read_b32 over kh*kw=9 taps), only run once in
                    // prologue.
                    const element_t* wei_elem = reinterpret_cast<const element_t*>(lds_buf);
                    const int k_stride        = cfg.kh * cfg.kw * GROUP_SIZE;
                    const int base_k          = stage_group * GROUP_SIZE;
                    const int c_lane          = wave_half * 16 + (lane % 16);
                    const int k_base          = (lane / 16) * 8;

#pragma unroll
                    for(int khw = 0; khw < cfg.kh * cfg.kw; khw++)
                    {
                        operand_t w_raw;
                        for(int i = 0; i < 8; i++)
                        {
                            int k_global = base_k + k_base + i;
                            int idx      = k_global * k_stride + khw * GROUP_SIZE + c_lane;
                            w_raw[i]     = wei_elem[idx];
                        }
                        weights_reg[J * cfg.kh * cfg.kw + khw] = Traits::to_mfma_operand(w_raw);
                    }
                }
            }
            else
            {
                // Fprop: linear weight read in MFMA operand layout. Each lane
                // reads one operand_t (8 elements) per (k_global, khw) row.
                // wave_half selects which 16-channel half this wave handles.
                auto lane_k    = OperandLayout::outer(lane);
                auto lane_c8_w = OperandLayout::inner(lane) / 8;

                auto k_global = stage_group * GROUP_SIZE + wave_half * 16 + lane_k;

                // operand_t has size GROUP_UINT4 uint4 slots: 1 for fp16/bf16,
                // 2 for tf32. weights_lds in operand_t units so the index step
                // along khw is GROUP_UINT4 / UINT4_PER_LANE_FRAGMENT.
                constexpr int LANE_FRAGS_PER_GROUP = GROUP_UINT4 / UINT4_PER_LANE_FRAGMENT;
                const operand_t* weights_lds       = reinterpret_cast<const operand_t*>(lds_buf);
#pragma unroll
                for(int khw = 0; khw < cfg.kh * cfg.kw; khw++)
                {
                    operand_t w_raw =
                        *(weights_lds + k_global * (cfg.kh * cfg.kw * LANE_FRAGS_PER_GROUP) +
                          khw * LANE_FRAGS_PER_GROUP + lane_c8_w);
                    weights_reg[J * cfg.kh * cfg.kw + khw] = Traits::to_mfma_operand(w_raw);
                }
            }
        });
    }

    // Ensure all threads have finished reading weights from LDS before
    // the input buffer_load_lds overwrites the same lds_buf region.
    __syncthreads();

    // Load depth tap TAP of input row y into ring slot SLOT.
    //
    // Every call issues LOAD_PASSES loads; a tap past taps.count or a row at or past hi_eff loads
    // from the out-of-bounds offset, which returns 0.
    auto issue_ring = [&]<int SLOT, int TAP>(int y) {
        const bool real =
            TAP < taps.count && y < hi_eff && (cfg.dilation == 1 || y % cfg.dilation == 0);
        int row_idx = taps.plane[TAP] * hi + y / cfg.dilation;
        // Opaque, so the per-tap sums stay scalar instead of being hoisted into spilling VGPRs.
        if constexpr(DT == DataType::tf32 && cfg.kd >= 5)
            row_idx = __builtin_amdgcn_readfirstlane(row_idx);
        const RowLoad row = row_load(row_idx);
        issue_ring_row<LOAD_PASSES>(row.rsrc,
                                    input_lds + SLOT * INPUT_LDS_BUFFER_UINT4,
                                    real,
                                    row.offset,
                                    oob,
                                    load_active,
                                    load_nothing,
                                    store_input_lds_pass,
                                    input_voffset_pass);
    };

    // Prologue: load the first PREFETCH steps.
    if(taps.count > 0)
        static_for<PREFETCH>([&]<int J>() {
            issue_ring.template operator()<J % NUM_INPUT_LDS_BUFFERS, J % cfg.kd>(J / cfg.kd);
        });

    // Map lanes to MFMA matrix coordinates.
    const int lane_q_in   = OperandLayout::outer(lane);
    const int lane_c8_in  = OperandLayout::inner(lane) / 8;
    const int lane_q_out  = ResultLayout::outer(lane);
    const int lane_c4_out = ResultLayout::inner(lane) / 4;

    // Map threads to output addresses for transferring through LDS to global
    // memory. Output per lane is 4 elements: uint2 (fp16/bf16) or uint4 (tf32).
    const bool store_active      = (tid < STORE_VECS);
    const uint4* load_output_lds = nullptr;
    uint4* store_output_global   = nullptr;
    if(store_active)
    {
        int c_uint4;
        int col;
        if constexpr(Traits::needs_lds_pack)
        {
            // fp16/bf16: naive modulo works because BLOCK_C_UINT4 divides
            // tid evenly within each row across the STORE_VECS range.
            c_uint4 = tid % BLOCK_C_UINT4;
            col     = tid / BLOCK_C_UINT4;
        }
        else
        {
            // SwizzleT_fp32::c4 has a `(4*x) % C4` correction that does not
            // vanish for all C4, so use the swizzle inverses.
            col     = Sw::x(tid);
            c_uint4 = Sw::c4(tid);
        }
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

    InputRingWait<PREFETCH, LOAD_PASSES, COUNT_STORES> ring_wait(store_output_global != nullptr);

    // Pre-compute the kw input LDS offsets (uint4 units) for this thread.
    // Each lane reads operand_t (= UINT4_PER_LANE_FRAGMENT consecutive uint4s)
    // per filter column S. For fp16/bf16 this is one uint4 per lane; for tf32
    // it is two contiguous uint4 read together as fp32x8.
    int input_lds_offsets[cfg.kw];
    bool input_lds_mask[cfg.kw]; // only meaningful for dilation > 1
    static_for<cfg.kw>([&]<int S>() {
        if constexpr(cfg.dilation > 1)
        {
            int dilated_global = (block_q - px) + lane_q_in + S;
            // C++ % truncates toward zero, so -1 % 2 == -1 (not 0); == 0 is correct.
            bool is_real         = (dilated_global % cfg.dilation == 0);
            int lds_col          = is_real ? (dilated_global / cfg.dilation - compact_base) : 0;
            input_lds_offsets[S] = Sw::offset_uint4(
                lds_col, wave_group * GROUP_UINT4 + lane_c8_in * UINT4_PER_LANE_FRAGMENT);
            input_lds_mask[S] = is_real;
        }
        else
        {
            input_lds_offsets[S] = Sw::offset_uint4(
                lane_q_in + S, wave_group * GROUP_UINT4 + lane_c8_in * UINT4_PER_LANE_FRAGMENT);
            input_lds_mask[S] = true;
        }
    });

    // Pre-compute the output LDS swizzle offset (thread-constant). Single
    // write per lane: wave_half selects which 16-channel half. The output
    // stride along C is GROUP_SIZE/4 (in lds_unit_t units, where lds_unit_t
    // is uint2 for fp16/bf16 = 4 ch; uint4 for tf32 = 4 ch).
    constexpr int LANE_GROUP_C4 = GROUP_SIZE / 4; // 8 lds_unit_t strips per group
    int output_lds_offset;
    bool output_lane_active;
    auto output_offset_fn = [](int x, int c4) constexpr -> int {
        if constexpr(Traits::needs_lds_pack)
            return Sw::offset_uint2(x, c4);
        else
            return Sw::offset_uint4(x, c4);
    };
    if constexpr(cfg.stride == 2)
    {
        output_lane_active = (lane_q_out % 2 == 0);
        output_lds_offset  = output_offset_fn(
            lane_q_out / 2, wave_group * LANE_GROUP_C4 + wave_half * 4 + lane_c4_out);
    }
    else
    {
        output_lane_active = true;
        output_lds_offset =
            output_offset_fn(lane_q_out, wave_group * LANE_GROUP_C4 + wave_half * 4 + lane_c4_out);
    }

    // Circular buffer of accumulators: one per filter row (single output half per wave).
    constexpr auto Zero = fp32x4_t{0.f, 0.f, 0.f, 0.f};
    fp32x4_t acc[cfg.kh];
    for(int i = 0; i < cfg.kh; i++)
        acc[i] = Zero;

    // Start step K = Y_LOCAL * kd + T of the row triple that begins at row y_first: wait
    // for its input row, then refill the slot the previous step read. False when the step
    // has no live tap, which then computes nothing.
    auto begin_step = [&]<int K>(int y_first) -> bool {
        if(taps.count == 0)
            return false;
        ring_wait.wait_and_barrier();
        constexpr int KN = K + PREFETCH;
        issue_ring.template operator()<KN % NUM_INPUT_LDS_BUFFERS, KN % cfg.kd>(y_first +
                                                                                KN / cfg.kd);
        return K % cfg.kd < taps.count;
    };

    // Flush one accumulator slot to global memory via the LDS staging area.
    //   1. fp16/bf16: packed_convert<element_t>(slot) + uint2 store;
    //      tf32: raw uint4 store (accumulator already fp32x4 = uint4).
    //   2. Barrier to commit the LDS staging area.
    //   3. Coalesced HBM uint4 store via *load_output_lds.
    auto flush_p = [&](fp32x4_t slot, int p_out) {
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

        if constexpr(Traits::needs_lds_pack)
        {
            auto out_reg           = packed_convert<element_t>(slot);
            auto* store_output_lds = reinterpret_cast<lds_unit_t*>(output_lds);
            if constexpr(cfg.stride == 2)
            {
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

        // Commit the staging area. Drain only the LDS writes and keep the input ring's
        // loads in flight; __syncthreads would also wait for vmcnt 0.
        bunnies::arch_cdna4::s_wait_lgkmcnt<0>();
        __builtin_amdgcn_s_barrier();

        if(store_output_global)
        {
            const int wo_row = (cfg.stride == 2) ? (p_out / 2) : p_out;
            __builtin_nontemporal_store(
                std::bit_cast<bunnies::uint32x4>(*load_output_lds),
                reinterpret_cast<bunnies::uint32x4*>(&store_output_global[wo_row * wo_stride]));
        }
        ring_wait.stored();
    };

    // Main loop iterates over input rows (dilated rows for dilation > 1).
    for(int y_base = 0; y_base + cfg.kh <= hi_eff; y_base += cfg.kh)
    {
        static_for<cfg.kh>([&]<int Y_LOCAL>() {
            int y = y_base + Y_LOCAL;
            static_for<cfg.kd>([&]<int T>() {
                constexpr int K = Y_LOCAL * cfg.kd + T;
                if(!begin_step.template operator()<K>(y_base))
                    return;

                static_for<cfg.kw>([&]<int S>() {
                    const operand_t* lds_ptr = reinterpret_cast<const operand_t*>(
                        input_lds + (K % NUM_INPUT_LDS_BUFFERS) * INPUT_LDS_BUFFER_UINT4 +
                        input_lds_offsets[S]);
                    operand_t input_raw = *lds_ptr;

                    if constexpr(cfg.dilation > 1)
                    {
                        bool row_is_real = (y % cfg.dilation == 0);
                        if(!row_is_real || !input_lds_mask[S])
                            input_raw = operand_t{0, 0, 0, 0, 0, 0, 0, 0};
                    }

                    // Per-S input split (caller-side pre-split contract): for tf32
                    // this is one fp32 -> bf16-pair conversion reused across the R
                    // taps; for fp16/bf16 it is the identity.
                    mfma_operand_t input_reg = Traits::to_mfma_operand(input_raw);

                    static_for<cfg.kh>([&]<int R>() {
                        constexpr int p_idx = (Y_LOCAL - R + cfg.kh) % cfg.kh;
                        if constexpr(cfg.direction == Direction::Dgrad)
                            acc[p_idx] = mfma_16x16x32(
                                weights_reg[T * cfg.kh * cfg.kw + (cfg.kh - 1 - R) * cfg.kw +
                                            (cfg.kw - 1 - S)],
                                input_reg,
                                acc[p_idx]);
                        else
                            acc[p_idx] =
                                mfma_16x16x32(weights_reg[T * cfg.kh * cfg.kw + R * cfg.kw + S],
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

    // Remainder: the hi_eff % kh leftover rows.
    {
        int y_rem_base = (hi_eff / cfg.kh) * cfg.kh;
        static_for<cfg.kh>([&]<int Y_LOCAL>() {
            if(Y_LOCAL >= hi_eff % cfg.kh)
                return;
            int y = y_rem_base + Y_LOCAL;
            static_for<cfg.kd>([&]<int T>() {
                constexpr int K = Y_LOCAL * cfg.kd + T;
                if(!begin_step.template operator()<K>(y_rem_base))
                    return;

                static_for<cfg.kw>([&]<int S>() {
                    const operand_t* lds_ptr = reinterpret_cast<const operand_t*>(
                        input_lds + (K % NUM_INPUT_LDS_BUFFERS) * INPUT_LDS_BUFFER_UINT4 +
                        input_lds_offsets[S]);
                    operand_t input_raw = *lds_ptr;

                    if constexpr(cfg.dilation > 1)
                    {
                        bool row_is_real = (y % cfg.dilation == 0);
                        if(!row_is_real || !input_lds_mask[S])
                            input_raw = operand_t{0, 0, 0, 0, 0, 0, 0, 0};
                    }

                    mfma_operand_t input_reg = Traits::to_mfma_operand(input_raw);

                    static_for<cfg.kh>([&]<int R>() {
                        constexpr int p_idx = (Y_LOCAL - R + cfg.kh) % cfg.kh;
                        if constexpr(cfg.direction == Direction::Dgrad)
                            acc[p_idx] = mfma_16x16x32(
                                weights_reg[T * cfg.kh * cfg.kw + (cfg.kh - 1 - R) * cfg.kw +
                                            (cfg.kw - 1 - S)],
                                input_reg,
                                acc[p_idx]);
                        else
                            acc[p_idx] =
                                mfma_16x16x32(weights_reg[T * cfg.kh * cfg.kw + R * cfg.kw + S],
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

    // The ring still has loads past the last row in flight; let them land before the
    // workgroup's LDS can be handed on.
    bunnies::arch_cdna4::s_wait_vmcnt<0>();

    // Tail: flush output rows whose last input contribution would land at y >= hi_eff.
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
            dispatch<cfg.kh>(p_idx, [&]<int P>() {
                slot   = acc[P];
                acc[P] = Zero;
            });
            flush_p(slot, p_out);
        }
    }
}

// Compute grouped convolution with stride 1 or 2 and group size 32.
//
// This kernel assumes the number of input and output channels is the same.
//
// Input layout: N hi wi C_UINT4
// Weights layout: K kh kw GROUP_UINT4
// Output layout: N ho wo K_UINT4
template <Config cfg, DataType DT>
// A conv3d tile holds kd taps of weights; let small workgroups claim the registers. So does
// tf32, whose 72 KiB weight stage at 2 groups per workgroup limits a CU to two workgroups.
__global__ __launch_bounds__(
    cfg.kd == 1 && DT != DataType::tf32
        ? 1024
        : cfg.block_size()) void conv2d_grouped_32c_nhwc_cdna4(const ToType<DT>* __restrict__ in,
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
    conv2d_grouped_32c_cdna4_nhwc_impl<cfg, DT>(in,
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
    // Bridge par.input_type (runtime) to DT (compile-time) for kernel instantiation.
    auto typed_launch = [&]<DataType DT>() {
        using dtype = ToType<DT>;
        auto view   = SizeView<cfg.direction>(par);
        conv2d_grouped_32c_nhwc_cdna4<cfg, DT>
            <<<lp.grid, lp.block_size, lp.dynamic_shared_bytes, stream>>>(
                static_cast<const dtype*>(in),
                static_cast<const dtype*>(wei),
                1.0,
                0.0,
                static_cast<dtype*>(out),
                par.n,
                par.groups,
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
    dispatch_input_type(par.input_type, typed_launch);
}

// The kernel launch_impl<cfg> launches on `par`.
template <Config cfg>
KernelHandles kernel_handles(const Device&, const ConvParams& par)
{
    KernelHandles handles;
    dispatch_input_type(par.input_type, [&]<DataType DT>() {
        handles.main = kernel_handle(conv2d_grouped_32c_nhwc_cdna4<cfg, DT>);
    });
    return handles;
}

class Grouped_32C_ConvKernel : public GroupedConvKernel
{
public:
    constexpr Grouped_32C_ConvKernel(const Config& cfg, LaunchFn launch_fn)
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

        if(cfg_.direction == Direction::Dgrad)
        {
            // Dgrad swaps stride <-> dilation relative to forward params.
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

        if((par.groups % cfg_.groups_per_wg) != 0)
            return false;

        if(!grid_fits(get_launch_params(dev, par)))
            return false;
        return true;
    }

    LaunchParams get_launch_params(const Device& /*dev*/, const ConvParams& par) const override
    {
        const int out_q          = (cfg_.direction == Direction::Dgrad) ? par.w : par.q;
        const int output_block_q = BLOCK_Q / cfg_.stride;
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
    // Each wave issues kh * kw MFMA 16×16×32 per input row and live depth tap, on the zero rows
    // of an upsampled dY too. Its input ring buffer loads every (row, tap) step.
    LaunchCost get_launch_cost(const Device& dev, const ConvParams& par) const override
    {
        return grouped_launch_cost(par,
                                   get_launch_params(dev, par),
                                   cfg_,
                                   {.mfma              = MFMA_16X16X32,
                                    .wave_row_mfmas    = cfg_.kh * cfg_.kw,
                                    .mfma_on_zero_rows = true,
                                    .waves             = cfg_.waves_per_wg(),
                                    .block_q           = BLOCK_Q,
                                    .group_size        = GROUP_SIZE,
                                    .load_cols         = cfg_.block_w()},
                                   resources_of(launched_kernels(dev, par).main),
                                   dev.cu_count);
    }
    bool supports_dims(int dims) const override { return dims == 2 || dims == 3; }
    KVDescriptor config_descriptor() const override { return config_fields(cfg_); }

protected:
    int group_channels() const override { return 32; }

private:
    const Config& cfg_;
};


} // namespace hipconv::cdna4::grouped_32c
