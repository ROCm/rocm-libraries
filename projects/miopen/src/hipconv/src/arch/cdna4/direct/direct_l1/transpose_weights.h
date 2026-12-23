#pragma once

#include "channels_last_layouts.h"
#include "weights_layout.h"
#include "transpose_weights_layout.h"
#include "transpose_lds_layout.h"
#include "memory.h"
#include "packed_ops.h"
#include "types.h"
#include "bunnies_cdna4.hpp"
#include "hipconv/conv_params.hpp"
#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

namespace hipconv::cdna4::direct_transpose_weights
{
constexpr int VEC_LEN    = 2;
constexpr int BLOCK_SIZE = 256;

constexpr int C_divisor = 64;

// 16-byte slots one K(16) x C(32) operand tile occupies (1024 bytes).
constexpr int TILE_SLOTS = 64;

// Planes the formatted weights store per operand tile: 2 for tf32's (big, small).
template <hipconv::DataType DT>
constexpr int store_planes()
{
    return DT == hipconv::DataType::tf32 ? 2 : 1;
}

// The formatter splits tf32 once, so the workspace holds bf16, as does DirectL1's input LDS.
using ::ToSplitType;

// Write one operand fragment to the formatted workspace. tile_slot is already scaled
// by store_planes(); tf32 puts its small plane in the tile after the big one.
template <hipconv::DataType DT, typename FragT>
__device__ inline void store_frag(ToSplitType<DT>* dst_v8_raw, int tile_slot, int lane, FragT frag)
{
    using fragx8_t =
        std::conditional_t<DT == hipconv::DataType::bf16 || DT == hipconv::DataType::tf32,
                           bf16x8_t,
                           fp16x8_t>;
    auto* dst_v8 = reinterpret_cast<fragx8_t*>(dst_v8_raw);
    if constexpr(DT == hipconv::DataType::tf32)
    {
        dst_v8[tile_slot + lane]              = frag.big;
        dst_v8[tile_slot + TILE_SLOTS + lane] = frag.small;
    }
    else
    {
        dst_v8[tile_slot + lane] = frag;
    }
}

// Format one K(Kwg) × C(64) block of a filter tap into a wavegroup's DirectL1 sub-tensor.
//
// Wave w writes the block's K(16) sub-tile w as two K(16) × C(32) operand tiles. Lane L's
// fragment, K row L%16 and channels (L/16)*8 .. +8, is contiguous in the channels-last
// filter, so the lane loads it into registers and stores it, tf32 split into bf16 planes.
//
// The wave's buffer window ends after its last K row in range, so rows past K read zeros.
// A fragment that extends past C loads by dword; each dword past C loads from the
// window's end, which reads zero.
//
// blockIdx.z (0 .. WavesK-1) selects the K partition; all sub-tensors share shape,
// so it is a pure offset on src (+wg*Kwg) and dst (+wg*sub-tensor).
//
// blockIdx.y carries (group, depth tap) as g*Kd + kd. Both axes are pure base
// shifts on src and dst, so one flat index addresses them both.
template <int Kh, int Kw, int Kwg, hipconv::DataType DT, int Kd = 1>
__device__ void transpose_weights_subtensor_impl(const ToType<DT>* __restrict__ src,
                                                 ToSplitType<DT>* __restrict__ dst,
                                                 int K,
                                                 int C,
                                                 int C_padded,
                                                 int Kq,
                                                 int Kwg_total)
{
    using T    = ToType<DT>;
    using arch = bunnies::arch_cdna4;
    static_assert(sizeof(T) == 2 || DT == hipconv::DataType::tf32,
                  "transpose_weights supports 2-byte element types and tf32");
    static_assert(Kwg % 16 == 0 && Kwg <= 64, "Kwg must be a multiple of 16, <= 64");

    constexpr int planes      = store_planes<DT>();
    constexpr int frag_dwords = 8 * (int)sizeof(T) / 4;
    constexpr int dword_chans = 4 / (int)sizeof(T);

    // K partition (blockIdx.z): a source K offset (wg*Kwg) and a dest sub-tensor.
    //
    // The dest base is the layout's wave_group axis (stride = one sub-tensor), scaled
    // by planes (see weights_loader.h).
    using DstSubLayout               = WeightsLayout<Kh, Kw, Kwg, 1, Kd>;
    const int wg                     = blockIdx.z;
    const int src_k_offset_in_stripe = wg * Kwg;
    ToSplitType<DT>* sub_dst =
        dst + static_cast<size_t>(planes * DstSubLayout(Kq * Kwg, C_padded).wave_group(wg).offset);

    // Group and depth tap (blockIdx.y = g*Kd + kd): base-pointer shifts on both
    // src and dst. The tap is a kd step on the dest, which sits inside kq.
    const int g     = blockIdx.y / Kd;
    const int wg_kd = blockIdx.y % Kd;
    src += static_cast<size_t>(g) * K * Kd * Kh * Kw * C;
    sub_dst += static_cast<size_t>(g) * planes * (static_cast<size_t>(Kq) * Kwg_total) * C_padded *
               Kd * Kh * Kw;
    sub_dst += static_cast<size_t>(planes * DstSubLayout(Kq * Kwg, C_padded).kd(wg_kd).offset);

    // Decode (c64, kh, kw, kq) from blockIdx.x, c64 fastest (k16 is a wave axis).
    const int c64_count = C_padded / 64;
    int b               = blockIdx.x;
    const int wg_c64    = b % c64_count;
    b /= c64_count;
    const int wg_kh = b % Kh;
    b /= Kh;
    const int wg_kw = b % Kw;
    b /= Kw;
    const int wg_kq = b;

    const int k16  = bunnies::wave_id();
    const int lane = bunnies::lane_id();

    const int c_base = wg_c64 * 64;
    const int k_base = wg_kq * Kwg_total + src_k_offset_in_stripe + k16 * 16;

    auto src_layout =
        ChannelsLastWeightsLayout<Kh, Kw, Kd>(K, C).kd(wg_kd).kh(wg_kh).kw(wg_kw).c(c_base);
    const int row_bytes = src_layout.strides().k() * (int)sizeof(T);
    const int rows      = min(max(K - k_base, 0), 16);
    // The clamp compiles to VALU; readfirstlane keeps the buffer resource in SGPRs.
    // rows * row_bytes fits in an int: K_padded >= 32, so kernel.h's check
    // formatted_weights_per_group <= INT32_MAX (2-byte units) bounds 16 rows' bytes.
    const int end     = __builtin_amdgcn_readfirstlane(rows * row_bytes);
    const auto rsrc   = arch::make_buffer(src + src_layout.k(k_base).offset, end / sizeof(T));
    const int row_off = (lane % 16) * row_bytes;

    bunnies::uint32x4 frag[2][frag_dwords / 4];
#pragma unroll
    for(int c32_idx = 0; c32_idx < 2; ++c32_idx)
    {
        const int c   = c32_idx * 32 + lane / 16 * 8;
        const int off = row_off + c * (int)sizeof(T);
        if(c_base + c + 8 <= C)
        {
#pragma unroll
            for(int q = 0; q < frag_dwords / 4; ++q)
                arch::buffer_load<16>::load(rsrc, &frag[c32_idx][q], off + 16 * q, 0);
        }
        else
        {
#pragma unroll
            for(int j = 0; j < frag_dwords; ++j)
            {
                uint32_t v;
                arch::buffer_load<4>::load(
                    rsrc, &v, c_base + c + j * dword_chans < C ? off + 4 * j : end, 0);
                frag[c32_idx][j / 4][j % 4] = v;
            }
        }
    }

    // sub_dst already carries the tap, so this steps only within one tap's slice.
    auto base = WeightsLayout<Kh, Kw, Kwg, 8, Kd>(Kq * Kwg, C_padded)
                    .kq(wg_kq)
                    .c64(wg_c64)
                    .kw(wg_kw)
                    .kh(wg_kh)
                    .k16(k16);

#pragma unroll
    for(int c32_idx = 0; c32_idx < 2; ++c32_idx)
    {
        const int tile_slot = planes * base.c32(c32_idx).offset;
        if constexpr(DT == hipconv::DataType::tf32)
        {
            const auto v =
                __builtin_bit_cast(fp32x8_t,
                                   __builtin_shufflevector(
                                       frag[c32_idx][0], frag[c32_idx][1], 0, 1, 2, 3, 4, 5, 6, 7));
            store_frag<DT>(sub_dst, tile_slot, lane, fp32xN_to_bf16_pair<8>(v));
        }
        else
        {
            using fragx8_t = std::conditional_t<DT == hipconv::DataType::bf16, bf16x8_t, fp16x8_t>;
            store_frag<DT>(
                sub_dst, tile_slot, lane, __builtin_bit_cast(fragx8_t, frag[c32_idx][0]));
        }
    }
}

template <int Kh, int Kw, int Kwg, hipconv::DataType DT, int Kd = 1>
__launch_bounds__(Kwg / 16 * 64) __global__
    void transpose_weights_kernel(const ToType<DT>* __restrict__ src,
                                  ToSplitType<DT>* __restrict__ dst,
                                  int K,
                                  int C,
                                  int C_padded,
                                  int Kq,
                                  int Kwg_total)
{
    transpose_weights_subtensor_impl<Kh, Kw, Kwg, DT, Kd>(src, dst, K, C, C_padded, Kq, Kwg_total);
}

// Dgrad weights pre-format: fprop format with operand axes swapped, filter flipped.
//
// Lets the dgrad compute kernel reuse the fprop weights loader and mma loop
// unchanged. Two transforms are baked in here:
//
//   1. Reduction swap C<->K. Dgrad reduces over the forward output channels (dout)
//      and produces din, so the dest operand is C(din) x K(dout), the transpose of
//      fprop's. The canonical source is din-contiguous (the opposite axis), so we
//      load it into LDS then DS_READ_B64_TR_B16 reads it back with din as the
//      operand M and dout as the reduction (as grouped_32c's dgrad does). The
//      8-per-lane tr-read fragment IS the operand, stored straight to dest slot lane*8.
//   2. Tap flip in every filter axis. Dgrad needs tap (Kd-1-kd, Kh-1-kh, Kw-1-kw);
//      baked in at the source read so the compute loop's tap pairing is unchanged.
//
// The dest is WeightsLayout with its "K" (output) bound to din and "C" (reduction)
// to dout. The wavegroup split is over din; dout is shared by both wavegroups.

// LDS row pitch for the dgrad [dout][din] tile.
//
// Absorbs a full 64-lane buffer_load_lds (256 bytes) so one row's OOB lanes land
// in pad, not the next row; the +8-fp16 over 128 also staggers rows across banks
// for the tr-read.
constexpr int DGRAD_LDS_DOUT_STRIDE = 136;

// LDS dout-row pitch (fp32) for the tf32 [dout][din] tile.
//
// gfx950 tr-reads are 16-bit only, so the tf32 store phase reads the 8 dout of a
// fragment one ds_read_b32 at a time. 66 makes 8 * 66 == 16 mod 64, spreading a wave's
// four dout-groups over four disjoint 16-bank ranges.
constexpr int DGRAD_LDS_DOUT_STRIDE_FP32 = 66;

template <typename T>
constexpr int dgrad_lds_dout_stride()
{
    return sizeof(T) == 4 ? DGRAD_LDS_DOUT_STRIDE_FP32 : DGRAD_LDS_DOUT_STRIDE;
}

template <int Kh, int Kw, int Kwg, hipconv::DataType DT, int Kd = 1>
__device__ void transpose_weights_dgrad_subtensor_impl(const ToType<DT>* __restrict__ src,
                                                       ToSplitType<DT>* __restrict__ dst,
                                                       int K_dout,
                                                       int C_din,
                                                       int C_padded_dout,
                                                       int Kq,
                                                       int Kwg_total)
{
    using T = ToType<DT>;
    static_assert(sizeof(T) == 2 || DT == hipconv::DataType::tf32,
                  "transpose_weights supports 2-byte element types and tf32");
    static_assert(Kwg % 16 == 0 && Kwg <= 64, "Kwg must be a multiple of 16, <= 64");
    using datatypex8_t = std::conditional_t<DT == hipconv::DataType::bf16, bf16x8_t, fp16x8_t>;
    using int16x4_t    = __attribute__((ext_vector_type(4))) short;
    using int16x8_t    = __attribute__((ext_vector_type(8))) short;

    constexpr int k16_count   = Kwg / 16;
    constexpr int planes      = store_planes<DT>();
    constexpr bool is_tf32    = (DT == hipconv::DataType::tf32);
    constexpr int DOUT_STRIDE = dgrad_lds_dout_stride<T>();

    // K partition (blockIdx.z): a source din offset (wg*Kwg) and a dest sub-tensor.
    //
    // The dest base is the layout's wave_group axis (stride = one sub-tensor), scaled
    // by planes (see weights_loader.h).
    using DstSubLayout                 = WeightsLayout<Kh, Kw, Kwg, 1, Kd>;
    const int wg                       = blockIdx.z;
    const int src_din_offset_in_stripe = wg * Kwg;
    ToSplitType<DT>* sub_dst =
        dst +
        static_cast<size_t>(planes * DstSubLayout(Kq * Kwg, C_padded_dout).wave_group(wg).offset);

    // Group and depth tap (blockIdx.y = g*Kd + kd): base-pointer shifts on both src
    // and dst, as in the fprop formatter. The tap is a kd step on the dest, which sits
    // inside kq.
    const int g     = blockIdx.y / Kd;
    const int wg_kd = blockIdx.y % Kd;
    src += static_cast<size_t>(g) * K_dout * Kd * Kh * Kw * C_din;
    sub_dst += static_cast<size_t>(g) * planes * (static_cast<size_t>(Kq) * Kwg_total) *
               C_padded_dout * Kd * Kh * Kw;
    sub_dst += static_cast<size_t>(planes * DstSubLayout(Kq * Kwg, C_padded_dout).kd(wg_kd).offset);

    // Decode (c64, kh, kw, kq) from blockIdx.x, c64 fastest (k16 is a wave axis now).
    //
    // One workgroup covers a dout(64) x din(Kwg) tile. The full-Kwg din span makes
    // each dout row load one coalesced 128-byte line (din is contiguous, the k16
    // sub-tiles adjacent in it) and fans the 8 inner tiles across all 4 waves.
    const int c64_count = C_padded_dout / 64;
    int b               = blockIdx.x;
    const int wg_c64    = b % c64_count;
    b /= c64_count;
    const int wg_kh = b % Kh;
    b /= Kh;
    const int wg_kw = b % Kw;
    b /= Kw;
    const int wg_kq = b;

    const int tid  = threadIdx.x;
    const int wave = tid / 64;
    const int lane = tid & 63;

    // 64 dout rows x DOUT_STRIDE source elements.
    __shared__ T lds[64 * DOUT_STRIDE];
    auto* lds_u4               = reinterpret_cast<uint4*>(lds);
    constexpr int lds_u4_count = (64 * DOUT_STRIDE * (int)sizeof(T)) / 16;
    for(int i = tid; i < lds_u4_count; i += BLOCK_SIZE)
        lds_u4[i] = uint4{0, 0, 0, 0};
    __syncthreads();

    // din base (dest "K"/output axis), the full Kwg width in this wavegroup's stripe.
    const int din_base = wg_kq * Kwg_total + src_din_offset_in_stripe;
    // dout base (dest "C"/reduction axis), shared by both wavegroups.
    const int dout_base = wg_c64 * 64;

    // Flipped filter taps.
    const int src_kd = Kd - 1 - wg_kd;
    const int src_kh = Kh - 1 - wg_kh;
    const int src_kw = Kw - 1 - wg_kw;

    // Source canonical layout: w[K=dout][Kd][Kh][Kw][C=din], din innermost.
    auto src_layout = ChannelsLastWeightsLayout<Kh, Kw, Kd>(K_dout, C_din);

    // Load phase: one buffer_load_lds per dout row, 32 lanes over the din(Kwg) run.
    //
    // Cap num_bytes so din-OOB and idle lanes zero the row pad, not the next row.
    constexpr int data_format = 1 << 15;
    const int valid_din       = C_din - din_base;
    const int valid_bytes     = valid_din > 0 ? valid_din * (int)sizeof(T) : 0;
    // Kwg din * 2 B is the real row; cap there so the higher lanes are OOB.
    constexpr int row_bytes = Kwg * (int)sizeof(T);
    const int din_num_bytes = valid_bytes < row_bytes ? valid_bytes : row_bytes;

    // Strength-reduce the per-row source offset to a running scalar add.
    //
    // Consecutive dout rows differ by a constant stride (Kh*Kw*C_din); the taps and
    // din base are fixed, so only the dout term advances. readfirstlane keeps it scalar.
    const int row_stride = __builtin_amdgcn_readfirstlane(src_layout.strides().k());
    int src_off          = __builtin_amdgcn_readfirstlane(
        src_layout.k(dout_base + wave * 16).kd(src_kd).kh(src_kh).kw(src_kw).c(din_base).offset);

    // Each of four waves loads 16 of the 64 dout rows.
    for(int d_iter = 0; d_iter < 16; ++d_iter, src_off += row_stride)
    {
        const int dout_local = wave * 16 + d_iter;
        if(dout_base + dout_local >= K_dout)
            continue; // dout-OOB row: LDS stays zero (padded reduction).

        const T* src_ptr = src + src_off;

        auto rsrc = __builtin_amdgcn_make_buffer_rsrc(
            const_cast<T*>(src_ptr), /*stride=*/0, din_num_bytes, data_format);

        T* lds_row = &lds[dout_local * DOUT_STRIDE];
        __builtin_amdgcn_raw_ptr_buffer_load_lds(
            rsrc, lds_row, /*bytes_per_lane=*/4, lane * 4, 0, 0, 0);
    }

    wait_vmcnt<0>();
    __syncthreads();

    // Store phase: read the LDS [dout][din] tile as operands, store lane*8.
    //
    // wave w handles k16 = w; waves beyond k16_count (none for Kwg=64) sit out.
    if(wave >= k16_count)
        return;
    const int k16 = wave;

    // sub_dst already carries the tap, so this steps only within one tap's slice.
    using DstLayout = WeightsLayout<Kh, Kw, Kwg, 8, Kd>;
    auto base =
        DstLayout(Kq * Kwg, C_padded_dout).kq(wg_kq).c64(wg_c64).kw(wg_kw).kh(wg_kh).k16(k16);

    if constexpr(is_tf32)
    {
        // No 32-bit transpose read exists, so spell out the mapping the tr16 path
        // below gets from the hardware shuffle: lane L's element j is at
        // (K = din = k16*16 + L%16, C = dout = c32*32 + (L/16)*8 + j).
        const int din_row  = k16 * 16 + (lane % 16);
        const int dout_grp = (lane / 16) * 8;

#pragma unroll
        for(int c32_idx = 0; c32_idx < 2; ++c32_idx)
        {
            fp32x8_t v;
#pragma unroll
            for(int j = 0; j < 8; ++j)
                v[j] = lds[(c32_idx * 32 + dout_grp + j) * DOUT_STRIDE + din_row];

            store_frag<DT>(
                sub_dst, planes * base.c32(c32_idx).offset, lane, fp32xN_to_bf16_pair<8>(v));
        }
    }
    else
    {
        auto* dst_v8 = reinterpret_cast<datatypex8_t*>(sub_dst);

        // M = din (contiguous, via col()), reduction = dout (strided, via row()).
        //
        // This wave's k16 sub-tile occupies LDS din columns [k16*16, +16).
        using TR            = TransposeLDSLayout<16, 32>;
        const int din_col   = k16 * 16 + TR::col(lane);
        const int dout_row0 = TR::row(lane, 0);
        const int dout_row1 = TR::row(lane, 1);

#pragma unroll
        for(int c32_idx = 0; c32_idx < 2; ++c32_idx)
        {
            // c32_idx selects which 32-dout half of the 64-row LDS tile.
            const int dout_half = 32 * c32_idx;
            auto* a0 =
                reinterpret_cast<int16x4_t*>(&lds[(dout_row0 + dout_half) * DOUT_STRIDE + din_col]);
            auto* a1 =
                reinterpret_cast<int16x4_t*>(&lds[(dout_row1 + dout_half) * DOUT_STRIDE + din_col]);

            int16x4_t r0 = __builtin_amdgcn_ds_read_tr16_b64_v4i16(a0);
            int16x4_t r1 = __builtin_amdgcn_ds_read_tr16_b64_v4i16(a1);

            datatypex8_t frag = __builtin_bit_cast(
                datatypex8_t, (int16x8_t){r0[0], r0[1], r0[2], r0[3], r1[0], r1[1], r1[2], r1[3]});

            dst_v8[base.c32(c32_idx).offset + lane] = frag;
        }
    }
}

template <int Kh, int Kw, int Kwg, hipconv::DataType DT, int Kd = 1>
__global__ void transpose_weights_dgrad_kernel(const ToType<DT>* __restrict__ src,
                                               ToSplitType<DT>* __restrict__ dst,
                                               int K_dout,
                                               int C_din,
                                               int C_padded_dout,
                                               int Kq,
                                               int Kwg_total)
{
    transpose_weights_dgrad_subtensor_impl<Kh, Kw, Kwg, DT, Kd>(
        src, dst, K_dout, C_din, C_padded_dout, Kq, Kwg_total);
}

inline constexpr int make_divisible(int n, int divisor)
{
    int dm1 = divisor - 1;
    return (n + dm1) & ~dm1;
}

// Padded channel counts: K to a multiple of WavesK*Kwg, C to a multiple of 64.
//
// k_padded_override, when > 0, forces K_padded (the K-partition may pad the block
// count past the plain block_k rounding, adding pure-pad K-blocks the buffer must
// hold). It must be a multiple of WavesK*Kwg and >= the plain rounding.
template <int Kwg, int WavesK = 2>
inline void
get_padded_channels(int K, int C, int& K_padded, int& C_padded, int k_padded_override = 0)
{
    K_padded = k_padded_override > 0 ? k_padded_override : make_divisible(K, WavesK * Kwg);
    C_padded = make_divisible(C, C_divisor);
}

// The grid of both transpose kernels over K(k_padded) × C(c_padded) per group.
//
// x = Kq × C/64 × Kw × Kh (c64 fastest), y = group × Kd + depth tap, z = K partition.
inline dim3
transpose_grid(int k_padded, int c_padded, int kh, int kw, int kd, int groups, int waves_k, int kwg)
{
    return dim3(k_padded / (waves_k * kwg) * (c_padded / 64) * kw * kh, groups * kd, waves_k);
}

// Threads per fprop transpose workgroup: one wave per K(16) sub-tile of its K(kwg) block.
constexpr int fprop_transpose_block(int kwg)
{
    return kwg / 16 * bunnies::arch_cdna4::wave_size;
}

// Host launch wrapper (fprop).
//
// Caller owns device allocations:
//   src: K * Kd * Kh * Kw * C elements, channels-last (raw, unpadded).
//   dst: >= WavesK * sub_elts (sub_elts = Kq*Kwg*Kd*Kh*Kw*C_padded,
//        Kq = ceil(K / (WavesK*Kwg))). OOB src coords land 0 in dst.
// The WavesK sub-tensors live adjacently, partition i owning K rows
// [q*WavesK*Kwg + i*Kwg, +Kwg). K/C are per-group; groups and depth taps format
// together via blockIdx.y as g*Kd + kd. WavesK defaults to 2; 4 packs K(256).
template <int Kh, int Kw, int Kwg, hipconv::DataType DT, int WavesK = 2, int Kd = 1>
inline void launch_transpose_weights(const ToType<DT>* d_src,
                                     ToSplitType<DT>* d_dst,
                                     int K,
                                     int C,
                                     int groups            = 1,
                                     hipStream_t stream    = 0,
                                     int k_padded_override = 0)
{
    static_assert(Kwg % 16 == 0 && Kwg >= 16 && Kwg <= 64, "Kwg must be in {16, 32, 48, 64}");

    constexpr int Kwg_total = WavesK * Kwg;

    int K_padded;
    int C_padded;
    get_padded_channels<Kwg, WavesK>(K, C, K_padded, C_padded, k_padded_override);
    const int Kq = K_padded / Kwg_total;

    transpose_weights_kernel<Kh, Kw, Kwg, DT, Kd>
        <<<transpose_grid(K_padded, C_padded, Kh, Kw, Kd, groups, WavesK, Kwg),
           dim3(fprop_transpose_block(Kwg)),
           0,
           stream>>>(d_src, d_dst, K, C, C_padded, Kq, Kwg_total);
}

// Dgrad host launch wrapper.
//
// Mirrors launch_transpose_weights but binds the dest "K" axis to din and "C" to
// dout, and runs the dgrad kernel (C<->K swap + tap flip).
//   d_src: canonical K_dout x Kd x Kh x Kw x C_din (raw, unpadded).
//   d_dst: >= WavesK * sub_elts (sub_elts = Kq*Kwg*Kd*Kh*Kw*C_padded_dout,
//          Kq = ceil(C_din / (WavesK*Kwg))). din-OOB / dout padding land 0.
//   Kwg: din output channels per K-partition wave.
// K_dout/C_din are per-group; groups and depth taps format together via blockIdx.y as
// g*Kd + kd. WavesK defaults to 2; 4 packs din(256).
template <int Kh, int Kw, int Kwg, hipconv::DataType DT, int WavesK = 2, int Kd = 1>
inline void launch_transpose_weights_dgrad(const ToType<DT>* d_src,
                                           ToSplitType<DT>* d_dst,
                                           int K_dout,
                                           int C_din,
                                           int groups            = 1,
                                           hipStream_t stream    = 0,
                                           int k_padded_override = 0)
{
    static_assert(Kwg % 16 == 0 && Kwg >= 16 && Kwg <= 64, "Kwg must be in {16, 32, 48, 64}");

    constexpr int Kwg_total = WavesK * Kwg;

    // dest "K" = din (split, padded to WavesK*Kwg); dest "C" = dout (padded to 64).
    // din_padded may be forced past the plain rounding by the K-partition (dgrad's
    // output/reduction swap makes din the padded output axis).
    int din_padded;
    int dout_padded;
    get_padded_channels<Kwg, WavesK>(C_din, K_dout, din_padded, dout_padded, k_padded_override);
    const int Kq = din_padded / Kwg_total;

    transpose_weights_dgrad_kernel<Kh, Kw, Kwg, DT, Kd>
        <<<transpose_grid(din_padded, dout_padded, Kh, Kw, Kd, groups, WavesK, Kwg),
           dim3(BLOCK_SIZE),
           0,
           stream>>>(d_src, d_dst, K_dout, C_din, dout_padded, Kq, Kwg_total);
}

} // namespace hipconv::cdna4::direct_transpose_weights
