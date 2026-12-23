#include "config.hpp"
#include "config_table.hpp"
#include "config_desc.hpp"

// Implements the weights-gradient (wgrad) kernel for grouped convolution with
// 8 channels per group, TF32 input/delta (fp32 in HBM, simulated via BF16 MFMA).
//
// Macro structure (H-streaming + double LDS ping-pong + acc[kh*kw] held across
// the full input height + atomicAdd cross-workgroup reduction) is identical to
// the BF16/FP16 sibling kernel grouped_8c_wgrad_fp16bf16.cpp. Two TF32-specific
// design points to keep in mind:
//
// 1) "BF16 pair" simulation. There is no native TF32 / fp32 16x16x32 MFMA on
//    CDNA4, so each fp32 operand is split into a (big, small) BF16 pair (top
//    16 bits + truncation residual). FOUR independent LDS regions hold the
//    big / small halves of input and delta so each ds_read_tr16_b64 still
//    reads a contiguous bf16x4. The dot product is expanded as
//        out = big_a * big_b + big_a * small_b + small_a * big_b
//    with the small*small term dropped (~2^-16 rel error per multiply, well
//    below TF32 precision). This expansion lives inside the
//    mfma_16x16x32(bf16_pair_x8, bf16_pair_x8, fp32x4) wrapper in
//    mfma_dispatch.h, shared with the tf32 path of grouped_8c.cpp
//    (fprop / dgrad).
//
// 2) Two-stage HBM->LDS ("issue + commit"). FP16/BF16 wgrad uses
//    buffer_load_lds to stream HBM bytes straight into LDS. TF32 needs the
//    fp32 -> BF16 pair conversion in registers between HBM and LDS, so we
//    split the transfer:
//        load_*_global  -> __builtin_amdgcn_raw_buffer_load_b128 (HBM -> VGPR)
//        commit_*_lds   -> fp32xN_to_bf16_pair + 2x ds_write_b64 (VGPR -> LDS)
//    issue still happens early in the iteration; commit waits on
//    wait_vmcnt<0> before writing both LDS halves. This preserves the
//    FP16/BF16 prefetch overlap pattern.
//
// LDS geometry, swizzle, wave grid, staging layout, and epilogue (LDS-staged
// coalesced atomicAdd) are unchanged from grouped_8c_wgrad_fp16bf16.cpp - see
// that file for the algorithmic baseline.
//
// As in the BF16/FP16 sibling, there is no native M(8) x N(8) x K(32) MFMA
// on CDNA4, so we (re)use mfma_16x16x32 as an 8x8x32 by feeding only the
// first 8 rows/columns of the A and B operands and discarding the rest of
// the 16x16 result tile in the epilogue.

#include "kv_descriptor.h"
#include "direction_field.h"
#include "bunnies_cdna4.hpp"
#include "grouped_conv_kernel.h"
#include "matrix_layout.h"
#include "swizzle.h"
#include "detail.h"
#include "types.h"
#include "../mfma_dispatch.h"
#include "../depth_taps.h"
#include "../launch_cost.h"
#include "mathutil.h"
#include "launch_params.h"
#include "transpose_lds_layout.h"
#include "hip_util.h"
#include "memory.h"
#include "packed_ops.h"
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

namespace hipconv::cdna4::grouped_8c_wgrad_tf32
{

using namespace hipconv;
using namespace hipconv::cdna4;


template <Config cfg>
__device__ void conv2d_grouped_8c_wgrad_tf32_cdna4_nhwc_impl(const float* __restrict__ input,
                                                             const float* __restrict__ delta,
                                                             float* __restrict__ wgrad,
                                                             int N,
                                                             int groups,
                                                             int /*c_per_group*/,
                                                             int /*k_per_group*/,
                                                             int hi,
                                                             int wi,
                                                             int ho,
                                                             int wo,
                                                             int /*fy*/,
                                                             int /*fx*/,
                                                             int /*sy*/,
                                                             int /*sx*/,
                                                             int /*dy*/,
                                                             int /*dx*/,
                                                             int py,
                                                             int px,
                                                             DepthParams dp)
{
    // Type setup. LDS holds BF16 pairs (operand type fed to mfma_16x16x32),
    // even though the kernel signature is fp32. The fp32 accumulator stays
    // in registers and is written to global memory as fp32 in the epilogue.
    //   ResultLayout<16, 16, 1, float>     - lane distribution of the
    //     fp32x4 accumulator under mfma_16x16x32.
    //   TransposeLayout<16, 32>            - lane decoding for ds_read_tr16_b64,
    //     identical to the fp16/bf16 8c wgrad.
    //   Sw = SwizzleT<BLOCK_C>             - same swizzle used by the
    //     fp16/bf16 8c wgrad. Applied here at uint2 (= bf16x4) granularity
    //     instead of uint4 (= bf16x8). The (x, c4) -> uint2 offset is the
    //     forward map; the local inverse below derives (col, c4) from a
    //     linear uint2 slot.
    using ResultLayout    = MatrixLayout<16, 16, 1, float>;
    using TransposeLayout = TransposeLDSLayout<16, 32>;
    using int16x4_t       = __attribute__((ext_vector_type(4))) short;
    using int16x8_t       = __attribute__((ext_vector_type(8))) short;
    using Sw              = SwizzleT<cfg.block_c()>;

    constexpr int GROUP_SIZE = cfg.group_size;
    constexpr int BLOCK_C    = cfg.block_c();
    constexpr int BLOCK_C4   = BLOCK_C / 4;
    constexpr int BLOCK_C8   = BLOCK_C / 8;

    constexpr int BLOCK_Q_TOTAL = cfg.wave_q32 * 32;
    constexpr int BLOCK_W_TOTAL = BLOCK_Q_TOTAL + (cfg.kw - 1);

    // Compute-stage LDS geometry. Four independent regions:
    //   input_big   /  input_small : BF16 halves of fp32 input  tile (W-wide)
    //   delta_big   /  delta_small : BF16 halves of fp32 delta tile (Q-wide)
    // Each region is double-buffered. Unit is uint2 (= bf16x4 = 1 c4 block).
    constexpr int NUM_INPUT_LDS_BUFFERS    = 2;
    constexpr int NUM_DELTA_LDS_BUFFERS    = 2;
    constexpr int INPUT_LDS_BUFFER_SIZE_U2 = BLOCK_C4 * BLOCK_W_TOTAL;
    constexpr int DELTA_LDS_BUFFER_SIZE_U2 = BLOCK_C4 * BLOCK_Q_TOTAL;

    // Two halves per region => *2 in the byte count.
    constexpr int COMPUTE_LDS_BYTES =
        (int)sizeof(bf16x4_t) * (NUM_INPUT_LDS_BUFFERS * INPUT_LDS_BUFFER_SIZE_U2 * 2 +
                                 NUM_DELTA_LDS_BUFFERS * DELTA_LDS_BUFFER_SIZE_U2 * 2);

    constexpr int WEIGHTS_PER_WG    = cfg.waves_per_wg * GROUP_SIZE * cfg.kh * cfg.kw * GROUP_SIZE;
    constexpr int STAGING_LDS_BYTES = WEIGHTS_PER_WG * (int)sizeof(float);
    constexpr int TOTAL_LDS_BYTES =
        COMPUTE_LDS_BYTES > STAGING_LDS_BYTES ? COMPUTE_LDS_BYTES : STAGING_LDS_BYTES;

    __shared__ char lds_raw[TOTAL_LDS_BYTES];

    // LDS layout: [input_big | input_small | delta_big | delta_small].
    bf16x4_t* input_big_lds   = reinterpret_cast<bf16x4_t*>(lds_raw);
    bf16x4_t* input_small_lds = input_big_lds + NUM_INPUT_LDS_BUFFERS * INPUT_LDS_BUFFER_SIZE_U2;
    bf16x4_t* delta_big_lds   = input_small_lds + NUM_INPUT_LDS_BUFFERS * INPUT_LDS_BUFFER_SIZE_U2;
    bf16x4_t* delta_small_lds = delta_big_lds + NUM_DELTA_LDS_BUFFERS * DELTA_LDS_BUFFER_SIZE_U2;

    const int tid  = threadIdx.x;
    const int wave = tid / WAVE_SIZE;
    const int lane = tid % WAVE_SIZE;

    // Wave mapping: each wave computes one group, all kw positions.
    const int wave_group = wave;

    const int block_group_idx = blockIdx.x;
    const int block_q         = static_cast<int>(blockIdx.y) * BLOCK_Q_TOTAL;
    const int block_group     = block_group_idx * cfg.waves_per_wg;
    const int block_c4        = block_group * (GROUP_SIZE / 4);

    const int C  = groups * GROUP_SIZE;
    const int C4 = C / 4;

    constexpr auto Zero = fp32x4_t{0.f, 0.f, 0.f, 0.f};
    fp32x4_t acc[cfg.kh * cfg.kw];
    for(int i = 0; i < cfg.kh * cfg.kw; i++)
        acc[i] = Zero;

    // Delta register circular buffer: kh rows × wave_q32 Q-tiles, each entry
    // holding a (big, small) pair (vs a single bf16x8_t in fp16/bf16 wgrad).
    bf16_pair_x8 delta_regs[cfg.kh][cfg.wave_q32];

    auto input_bytes = static_cast<size_t>(hi) * wi * C * sizeof(float);

    // Stride 2 runs as stride 1 over delta upsampled by UPS; off-sample rows/columns load as zeros.
    constexpr int UPS = cfg.stride;

    auto delta_bytes = static_cast<size_t>(ho) * wo * C * sizeof(float);

    // Multi-pass loading setup. HBM unit is uint4 (= fp32x4 = 4 channels);
    // each pass consumes one uint4 from HBM and emits two uint2 to LDS (big
    // and small halves). LDS row width in uint2 is BLOCK_C4.
    constexpr int INPUT_LOAD_PASSES = divup(BLOCK_W_TOTAL * BLOCK_C4, cfg.block_size());
    constexpr int DELTA_LOAD_PASSES = divup(BLOCK_Q_TOTAL * BLOCK_C4, cfg.block_size());

    // Per-pass LDS slot and (col, c4) coordinate, invariant across rows. Linear
    // uint2 slot `lds_idx_u2` is mapped to (col, c4) via the SwizzleT uint2
    // inverse. A uint2 slot is off_u2 = 2 * uint4_slot + c4m2, so the SwizzleT
    // uint4 inverses recover the coordinates directly; delegating keeps this in
    // lockstep with offset_uint2 (the per-row X_SHIFT rotation lives in one place).
    auto sw_x_uint2_inv  = [](int off_u2) -> int { return Sw::x(off_u2 / 2); };
    auto sw_c4_uint2_inv = [](int off_u2) -> int { return Sw::c8(off_u2 / 2) * 2 + off_u2 % 2; };

    // TransposeLDSLayout<16, 32>:
    //   K_L = 32 / (64 / 16) = 8, READS = 2
    //   row(lane, 0) = (lane/16)*8 + 0 + (lane/4)%4
    //   row(lane, 1) = (lane/16)*8 + 4 + (lane/4)%4
    //   col(lane)    = ((lane%4) % 4) * 4 = (lane%4) * 4
    // Each lane reads 8 elements (= 1 bf16x8) per region via 2 ds_read_tr16_b64.
    // For 8c, GROUP_SIZE_C4 = 2. Lanes with lane%4 >= 2 read from adjacent
    // groups, producing garbage in MFMA positions M/N >= 8 which we discard
    // in the epilogue.
    const int lane_row0 = TransposeLayout::row(lane, 0);
    const int lane_row1 = TransposeLayout::row(lane, 1);
    const int lane_col  = TransposeLayout::col(lane);

    constexpr int GROUP_SIZE_C4 = GROUP_SIZE / 4;
    const int lane_c4           = wave_group * GROUP_SIZE_C4 + lane_col / 4;

    // Load one (big, small) bf16x8 tile of delta from LDS to registers.
    // Build bf16x8 from 2 consecutive bf16x4 (row0, row1) per half; recompute
    // the swizzle to keep register pressure low.
    auto load_delta_q32_lds = [&](int buf, int q32) -> bf16_pair_x8 {
        int off0    = Sw::offset_uint2(q32 * 32 + lane_row0, lane_c4);
        int off1    = Sw::offset_uint2(q32 * 32 + lane_row1, lane_c4);
        auto* big_p = reinterpret_cast<int16x4_t*>(delta_big_lds + buf * DELTA_LDS_BUFFER_SIZE_U2);
        auto* small_p =
            reinterpret_cast<int16x4_t*>(delta_small_lds + buf * DELTA_LDS_BUFFER_SIZE_U2);
        int16x4_t b0 = __builtin_amdgcn_ds_read_tr16_b64_v4i16(&big_p[off0]);
        int16x4_t b1 = __builtin_amdgcn_ds_read_tr16_b64_v4i16(&big_p[off1]);
        int16x4_t s0 = __builtin_amdgcn_ds_read_tr16_b64_v4i16(&small_p[off0]);
        int16x4_t s1 = __builtin_amdgcn_ds_read_tr16_b64_v4i16(&small_p[off1]);
        bf16_pair_x8 r;
        r.big = __builtin_bit_cast(
            bf16x8_t, (int16x8_t){b0[0], b0[1], b0[2], b0[3], b1[0], b1[1], b1[2], b1[3]});
        r.small = __builtin_bit_cast(
            bf16x8_t, (int16x8_t){s0[0], s0[1], s0[2], s0[3], s1[0], s1[1], s1[2], s1[3]});
        return r;
    };

    auto load_delta_lds = [&](int buf, int slot) {
        static_for<cfg.wave_q32>(
            [&]<int Q32>() { delta_regs[slot][Q32] = load_delta_q32_lds(buf, Q32); });
    };

    // Load one (big, small) bf16x8 tile of input from LDS to registers.
    auto load_input_lds = [&](int buf, int s) -> bf16_pair_x8 {
        int off0    = Sw::offset_uint2(s + lane_row0, lane_c4);
        int off1    = Sw::offset_uint2(s + lane_row1, lane_c4);
        auto* big_p = reinterpret_cast<int16x4_t*>(input_big_lds + buf * INPUT_LDS_BUFFER_SIZE_U2);
        auto* small_p =
            reinterpret_cast<int16x4_t*>(input_small_lds + buf * INPUT_LDS_BUFFER_SIZE_U2);
        int16x4_t b0 = __builtin_amdgcn_ds_read_tr16_b64_v4i16(&big_p[off0]);
        int16x4_t b1 = __builtin_amdgcn_ds_read_tr16_b64_v4i16(&big_p[off1]);
        int16x4_t s0 = __builtin_amdgcn_ds_read_tr16_b64_v4i16(&small_p[off0]);
        int16x4_t s1 = __builtin_amdgcn_ds_read_tr16_b64_v4i16(&small_p[off1]);
        bf16_pair_x8 r;
        r.big = __builtin_bit_cast(
            bf16x8_t, (int16x8_t){b0[0], b0[1], b0[2], b0[3], b1[0], b1[1], b1[2], b1[3]});
        r.small = __builtin_bit_cast(
            bf16x8_t, (int16x8_t){s0[0], s0[1], s0[2], s0[3], s1[0], s1[1], s1[2], s1[3]});
        return r;
    };

    const WgradDepthBlock depth_block = wgrad_depth_block(blockIdx.z, dp);
    if(!depth_block.live)
        return;
    const int block_tap   = depth_block.tap;
    const int block_plane = depth_block.delta_plane;
    const int block_n     = depth_block.input_plane;
    using arch            = bunnies::arch_cdna4;
    // Each buffer descriptor spans the workgroup's plane of X or dY; grouped_wgrad_planes_fit
    // bounds the span.
    const auto input_rsrc =
        arch::make_buffer(input + (size_t)block_n * hi * wi * C, input_bytes / sizeof(float));
    const auto delta_rsrc =
        arch::make_buffer(delta + (size_t)block_plane * ho * wo * C, delta_bytes / sizeof(float));
    {
        // Per-pass load info, invariant across rows. Each pass corresponds to
        // one uint2 LDS slot at index `lds_idx_u2 = tid + pass * block_size`;
        // the (col, c4) coordinates are recovered via the SwizzleT uint2 inverse
        // and the matching HBM offset is precomputed.
        // global_offset = input_bytes is the OOB sentinel.
        uint32_t input_global_offsets[INPUT_LOAD_PASSES];
        bool input_active[INPUT_LOAD_PASSES];
        bf16x4_t* input_big_addrs[INPUT_LOAD_PASSES];
        bf16x4_t* input_small_addrs[INPUT_LOAD_PASSES];
        for(int pass = 0; pass < INPUT_LOAD_PASSES; pass++)
        {
            int lds_idx_u2          = tid + pass * cfg.block_size();
            input_active[pass]      = (lds_idx_u2 < BLOCK_W_TOTAL * BLOCK_C4);
            input_big_addrs[pass]   = &input_big_lds[lds_idx_u2];
            input_small_addrs[pass] = &input_small_lds[lds_idx_u2];
            if(input_active[pass])
            {
                int col        = sw_x_uint2_inv(lds_idx_u2);
                int c4_idx     = sw_c4_uint2_inv(lds_idx_u2);
                int global_col = (block_q - px) + col;
                if(global_col >= 0 && global_col < wi)
                    input_global_offsets[pass] =
                        sizeof(uint4) * ((size_t)global_col * C4 + block_c4 + c4_idx);
                else
                    input_global_offsets[pass] = static_cast<uint32_t>(input_bytes);
            }
        }

        uint32_t delta_global_offsets[DELTA_LOAD_PASSES];
        bool delta_active[DELTA_LOAD_PASSES];
        bf16x4_t* delta_big_addrs[DELTA_LOAD_PASSES];
        bf16x4_t* delta_small_addrs[DELTA_LOAD_PASSES];
        for(int pass = 0; pass < DELTA_LOAD_PASSES; pass++)
        {
            int lds_idx_u2          = tid + pass * cfg.block_size();
            delta_active[pass]      = (lds_idx_u2 < BLOCK_Q_TOTAL * BLOCK_C4);
            delta_big_addrs[pass]   = &delta_big_lds[lds_idx_u2];
            delta_small_addrs[pass] = &delta_small_lds[lds_idx_u2];
            if(delta_active[pass])
            {
                int col      = sw_x_uint2_inv(lds_idx_u2);
                int c4_idx   = sw_c4_uint2_inv(lds_idx_u2);
                int global_q = block_q + col;
                if(global_q >= 0 && global_q % UPS == 0 && global_q / UPS < wo)
                    delta_global_offsets[pass] =
                        sizeof(uint4) * ((size_t)(global_q / UPS) * C4 + block_c4 + c4_idx);
                else
                    delta_global_offsets[pass] = static_cast<uint32_t>(delta_bytes);
            }
        }

        const size_t input_row_stride = (size_t)wi * C4 * sizeof(uint4);
        const size_t delta_row_stride = (size_t)wo * C4 * sizeof(uint4);

        // Register staging for the fp32 data fetched in load_*_global before
        // commit_*_lds writes the BF16 pair halves to LDS.
        fp32x4_t input_pending[NUM_INPUT_LDS_BUFFERS][INPUT_LOAD_PASSES];
        fp32x4_t delta_pending[NUM_DELTA_LDS_BUFFERS][DELTA_LOAD_PASSES];

        // Asynchronous HBM->VGPR raw load (one uint4 = fp32x4 per pass).
        auto load_input_global = [&](int buf, int y) {
            for(int pass = 0; pass < INPUT_LOAD_PASSES; pass++)
            {
                if(input_active[pass])
                {
                    uint32_t global_offset = (y >= 0 && y < hi)
                                                 ? input_global_offsets[pass] + y * input_row_stride
                                                 : static_cast<uint32_t>(input_bytes);
                    auto raw =
                        __builtin_amdgcn_raw_buffer_load_b128(input_rsrc, global_offset, 0, 0);
                    input_pending[buf][pass] = __builtin_bit_cast(fp32x4_t, raw);
                }
            }
        };

        auto load_delta_global = [&](int buf, int p) {
            for(int pass = 0; pass < DELTA_LOAD_PASSES; pass++)
            {
                if(delta_active[pass])
                {
                    uint32_t global_offset =
                        (p >= 0 && p % UPS == 0 && p / UPS < ho)
                            ? delta_global_offsets[pass] + (p / UPS) * delta_row_stride
                            : static_cast<uint32_t>(delta_bytes);
                    auto raw =
                        __builtin_amdgcn_raw_buffer_load_b128(delta_rsrc, global_offset, 0, 0);
                    delta_pending[buf][pass] = __builtin_bit_cast(fp32x4_t, raw);
                }
            }
        };

        // Commit pending fp32 data to LDS as a (big, small) BF16 pair.
        // Must be called only after the corresponding load_*_global has
        // retired (wait_vmcnt<0>). Two ds_write_b64 per pass per region.
        auto commit_input_lds = [&](int buf) {
            for(int pass = 0; pass < INPUT_LOAD_PASSES; pass++)
            {
                if(input_active[pass])
                {
                    auto pair = fp32xN_to_bf16_pair(input_pending[buf][pass]);
                    *(input_big_addrs[pass] + buf * INPUT_LDS_BUFFER_SIZE_U2)   = pair.big;
                    *(input_small_addrs[pass] + buf * INPUT_LDS_BUFFER_SIZE_U2) = pair.small;
                }
            }
        };

        auto commit_delta_lds = [&](int buf) {
            for(int pass = 0; pass < DELTA_LOAD_PASSES; pass++)
            {
                if(delta_active[pass])
                {
                    auto pair = fp32xN_to_bf16_pair(delta_pending[buf][pass]);
                    *(delta_big_addrs[pass] + buf * DELTA_LDS_BUFFER_SIZE_U2)   = pair.big;
                    *(delta_small_addrs[pass] + buf * DELTA_LDS_BUFFER_SIZE_U2) = pair.small;
                }
            }
        };

        // Prologue: pre-fill the delta circular buffer with the kh-1 rows
        // before main loop. Same pattern as fp16/bf16 wgrad, plus an explicit
        // commit_delta_lds because TF32 needs the fp32 -> BF16 pair conversion
        // before the LDS write.
        for(int r = 0; r < cfg.kh - 1; r++)
        {
            int p = py - (cfg.kh - 1) + r;
            load_delta_global(0, p);
            wait_vmcnt<0>();
            commit_delta_lds(0);
            __syncthreads();
            load_delta_lds(0, r);
            __syncthreads();
        }

        // Issue first input row load and first main-loop delta load.
        load_input_global(0, 0);
        load_delta_global(0, py);

        int tic = 1;
        int toc = 0;

        // Process a full kh-block of rows. Per iteration: wait for the
        // previous HBM loads to retire, commit the fp32 -> BF16 pairs to
        // LDS, kick off the next async HBM loads, load the next delta slot
        // from LDS into registers, then run the 3-term BF16 MFMA expansion
        // for every (S, Q32, R) in the kh-block via the mfma_16x16x32
        // bf16_pair_x8 wrapper.
        auto process_kh_block = [&](int y_base) {
            static_for<cfg.kh>([&]<int Y_LOCAL>() {
                int y = y_base + Y_LOCAL;

                wait_vmcnt<0>();
                commit_input_lds(toc);
                commit_delta_lds(toc);
                __syncthreads();

                if((y + 1) < hi)
                {
                    load_input_global(tic, y + 1);
                    load_delta_global(tic, y + 1 + py);
                }

                constexpr int DELTA_SLOT = (cfg.kh - 1 + Y_LOCAL) % cfg.kh;
                load_delta_lds(toc, DELTA_SLOT);

                static_for<cfg.kw>([&]<int S>() {
                    static_for<cfg.wave_q32>([&]<int Q32>() {
                        bf16_pair_x8 input_reg = load_input_lds(toc, Q32 * 32 + S);
                        static_for<cfg.kh>([&]<int R>() {
                            constexpr int SLOT  = (cfg.kh - 1 + Y_LOCAL - R + cfg.kh) % cfg.kh;
                            acc[R * cfg.kw + S] = mfma_16x16x32(
                                input_reg, delta_regs[SLOT][Q32], acc[R * cfg.kw + S]);
                        });
                    });
                });

                tic ^= 1;
                toc ^= 1;
            });
        };

        int y_base = 0;
        for(; y_base + cfg.kh <= hi; y_base += cfg.kh)
            process_kh_block(y_base);

        // Remainder: leftover rows that don't fill a full kh-block.
        {
            int num_remainder = hi - y_base;
            static_for<cfg.kh>([&]<int Y_LOCAL>() {
                if(Y_LOCAL >= num_remainder)
                    return;
                int y = y_base + Y_LOCAL;

                wait_vmcnt<0>();
                commit_input_lds(toc);
                commit_delta_lds(toc);
                __syncthreads();

                if((y + 1) < hi)
                {
                    load_input_global(tic, y + 1);
                    load_delta_global(tic, y + 1 + py);
                }

                constexpr int DELTA_SLOT = (cfg.kh - 1 + Y_LOCAL) % cfg.kh;
                load_delta_lds(toc, DELTA_SLOT);

                static_for<cfg.kw>([&]<int S>() {
                    static_for<cfg.wave_q32>([&]<int Q32>() {
                        bf16_pair_x8 input_reg = load_input_lds(toc, Q32 * 32 + S);
                        static_for<cfg.kh>([&]<int R>() {
                            constexpr int SLOT  = (cfg.kh - 1 + Y_LOCAL - R + cfg.kh) % cfg.kh;
                            acc[R * cfg.kw + S] = mfma_16x16x32(
                                input_reg, delta_regs[SLOT][Q32], acc[R * cfg.kw + S]);
                        });
                    });
                });

                tic ^= 1;
                toc ^= 1;
            });
        }
    }

    // Epilogue: LDS-staged coalesced atomicAdd.
    // Write accumulators -> LDS in weight-tile layout, then coalesced
    // atomicAdd from LDS. Only the valid 8x8 portion of the 16x16 MFMA
    // result is written (matching the 8c fp16/bf16 epilogue).
    float* staging_lds = reinterpret_cast<float*>(lds_raw);

    const int lane_k    = ResultLayout::outer(lane);
    const int k_in_tile = wave_group * GROUP_SIZE + lane_k;

    wait_vmcnt<0>();
    __syncthreads();

    for(int r = 0; r < cfg.kh; r++)
        for(int s = 0; s < cfg.kw; s++)
            for(int idx = 0; idx < 4; idx++)
            {
                int c_local = ResultLayout::inner(lane, idx);
                if(lane_k < GROUP_SIZE && c_local < GROUP_SIZE)
                {
                    int lds_offset = k_in_tile * cfg.kh * cfg.kw * GROUP_SIZE +
                                     r * cfg.kw * GROUP_SIZE + s * GROUP_SIZE + c_local;
                    staging_lds[lds_offset] = acc[r * cfg.kw + s][idx];
                }
            }
    __syncthreads();

    int global_k_base = block_group * GROUP_SIZE;
    float* wgrad_tile = wgrad + (size_t)global_k_base * dp.kd * cfg.kh * cfg.kw * GROUP_SIZE;
    // dW is [k][kd][kh][kw][c] and this block owns depth tap block_tap.
    constexpr int TAP_SIZE = cfg.kh * cfg.kw * GROUP_SIZE;
    // A uniform branch keeps the conv2d store loop free of the tap remap.
    auto add_tile = [&](auto dw_index) {
        for(int i = tid; i < WEIGHTS_PER_WG; i += cfg.block_size())
            atomicAdd(&wgrad_tile[dw_index(i)], staging_lds[i]);
    };
    if(dp.kd == 1)
        add_tile([](int i) { return i; });
    else
        add_tile([&](int i) { return dw_tap_index<TAP_SIZE>(i, block_tap, dp.kd); });

    // Reference BLOCK_C8 / BLOCK_C / hi / wi / ho / wo so the surface signature
    // matches the fp16/bf16 sibling even when unused.
    (void)BLOCK_C8;
    (void)BLOCK_C;
}

template <Config cfg>
__global__ void conv2d_grouped_8c_wgrad_tf32_nhwc_cdna4(const float* __restrict__ input,
                                                        const float* __restrict__ delta,
                                                        float* __restrict__ wgrad,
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
    conv2d_grouped_8c_wgrad_tf32_cdna4_nhwc_impl<cfg>(input,
                                                      delta,
                                                      wgrad,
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
    auto wgts_bytes = sizeof(float) * par.k * par.kd * par.kh * par.kw * par.channels_per_group();
    HIP_CHECK(hipMemsetAsync(out, 0, wgts_bytes, stream));
    conv2d_grouped_8c_wgrad_tf32_nhwc_cdna4<cfg>
        <<<lp.grid, lp.block_size, 0, stream>>>(static_cast<const float*>(in),
                                                static_cast<const float*>(wei),
                                                static_cast<float*>(out),
                                                par.n,
                                                par.groups,
                                                par.channels_per_group(),
                                                par.filters_per_group(),
                                                par.h,
                                                par.w,
                                                par.p,
                                                par.q,
                                                par.kh,
                                                par.kw,
                                                par.stride_h,
                                                par.stride_w,
                                                par.dilation_h,
                                                par.dilation_w,
                                                par.pad_h,
                                                par.pad_w,
                                                DepthParams::of(par));
}

// The kernel launch_impl<cfg> launches on `par`.
template <Config cfg>
KernelHandles kernel_handles(const Device&, const ConvParams&)
{
    return {.main = kernel_handle(conv2d_grouped_8c_wgrad_tf32_nhwc_cdna4<cfg>)};
}

class Grouped_8C_Wgrad_TF32_ConvKernel : public GroupedWgradConvKernel
{
public:
    constexpr Grouped_8C_Wgrad_TF32_ConvKernel(const Config& cfg, LaunchFn launch_fn)
        : GroupedWgradConvKernel(launch_fn)
        , cfg_(cfg)
    {
    }

    // This kernel is tf32-only: fp32 input/dY operands, fp32 dW result.
    bool is_applicable(const Device& /*dev*/, const ConvParams& par) const override
    {
        if(par.input_type != DataType::tf32)
            return false;
        if(par.weight_type != DataType::tf32)
            return false;
        if(par.output_grad_type() != DataType::fp32)
            return false;
        if(par.direction != Direction::Wgrad)
            return false;
        if(par.order != TensorOrder::NHWC)
            return false;
        if(par.weight_grad_type != DataType::fp32)
            return false;
        if(par.kh != 3 || par.kw != 3)
            return false;
        if(par.k != par.c)
            return false;
        if(par.channels_per_group() != group_channels())
            return false;
        if(par.c % group_channels() != 0)
            return false;
        if((par.stride_h != 1 && par.stride_h != 2) || par.stride_w != par.stride_h)
            return false;
        if(par.dilation_h != 1 || par.dilation_w != 1)
            return false;
        if(par.pad_h > par.kh - 1 || par.pad_w > par.kw - 1)
            return false;
        return grouped_wgrad_planes_fit(par, 1);
    }

    bool is_valid_config(const Device& dev, const ConvParams& par) const override
    {
        if(par.direction != cfg_.direction)
            return false;
        if((par.groups % cfg_.waves_per_wg) != 0)
            return false;
        if(cfg_.wave_q32 > 1 && cfg_.block_q() >= 2 * virtual_q(par))
            return false;
        if(par.stride_h != cfg_.stride || par.stride_w != cfg_.stride)
            return false;
        if(!grid_fits(get_launch_params(dev, par)))
            return false;
        return true;
    }

    LaunchParams get_launch_params(const Device& /*dev*/, const ConvParams& par) const override
    {
        auto blocks_q = divup(virtual_q(par), cfg_.block_q());
        auto blocks_c = divup(par.groups, cfg_.waves_per_wg);

        LaunchParams launch;
        launch.grid       = dim3(blocks_c, blocks_q, grid_extent(int64_t(par.n) * par.e * par.kd));
        launch.block_size = dim3(cfg_.block_size(), 1, 1);
        return launch;
    }
    // Each wave issues kw * wave_q32 * kh MFMA 16×16×32 per input row.
    LaunchCost get_launch_cost(const Device& dev, const ConvParams& par) const override
    {
        return grouped_wgrad_launch_cost(par,
                                         get_launch_params(dev, par),
                                         cfg_,
                                         {.mfma       = MFMA_16X16X32,
                                          .waves      = cfg_.waves_per_wg,
                                          .row_mfmas  = mfmas_per_row(),
                                          .group_size = cfg_.group_size},
                                         resources_of(launched_kernels(dev, par).main),
                                         dev.cu_count);
    }
    bool supports_dims(int dims) const override { return dims == 2 || dims == 3; }
    KVDescriptor config_descriptor() const override { return config_fields(cfg_); }

protected:
    int group_channels() const override { return 8; }
    int mfmas_per_row() const override { return cfg_.wave_q32; }
    bool supports_stride2() const override { return true; }

private:
    // Width of the upsampled delta grid the kernel walks.
    int virtual_q(const ConvParams& par) const { return (par.q - 1) * cfg_.stride + 1; }

    const Config& cfg_;
};


} // namespace hipconv::cdna4::grouped_8c_wgrad_tf32
