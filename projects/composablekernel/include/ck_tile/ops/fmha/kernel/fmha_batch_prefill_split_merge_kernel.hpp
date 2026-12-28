// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/host/device_prop.hpp"
#include "ck_tile/host/kernel_launch.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ck_tile {

// Merge of the two KV-split partial outputs of the gfx1250 batch-prefill page tile
// (FmhaBatchPrefillQrTdmPageTileKernel with KvSplits 2). For every (query, head) row:
//   O = (w0 * O0 + w1 * O1) / (w0 + w1),  w_s = exp(lse_s - max(lse_0, lse_1)).
// A split without keys (O_s = 0, lse_s = -inf) weighs 0; a row whose splits are both empty is 0.
// Workspace written by the split kernel, FP32, in the caller's layout (fmha_batch_prefill_args):
// partial O at split * split_stride_o_acc + row * stride_o_acc + head * nhead_stride_o_acc + d and
// LSE at split * split_stride_lse_acc + head * nhead_stride_lse_acc + row, where row is the query's
// position in the packed (group-mode) query dimension. One wave32 per (query, head) row, four rows
// per workgroup, the batch in grid y; max_seqlen_q * nhead must fit index_t (the KV split is for
// small grids). QueryTailRows_ R > 0 merges only each sequence's rows past its last full R-row tile
// (the rows of a query-tail split kernel).
template <typename ODataType_, index_t HeadDim_, index_t QueryTailRows_ = 0>
struct FmhaBatchPrefillSplitMergeKernel
{
    using ODataType                         = remove_cvref_t<ODataType_>;
    static constexpr index_t kHeadDim       = HeadDim_;
    static constexpr index_t kQueryTailRows = QueryTailRows_;
    static constexpr index_t kWaveSize      = 32;
    static constexpr index_t kRowsPerBlock  = 4;
    static constexpr index_t kBlockSize     = kWaveSize * kRowsPerBlock;
    static constexpr index_t kBlockPerCu    = 1;
    static_assert(kHeadDim % kWaveSize == 0, "each lane merges whole columns");

    struct Kargs
    {
        const float* partial_o;
        const float* lse;
        void* o_ptr;
        const int32_t* seqstart_q; // [batch + 1] packed query offsets
        index_t nhead;
        index_t stride_o_acc; // workspace strides (elements)
        index_t nhead_stride_o_acc;
        index_t split_stride_o_acc;
        index_t nhead_stride_lse_acc;
        index_t split_stride_lse_acc;
        index_t stride_o;       // O row stride (elements)
        index_t nhead_stride_o; // O head stride (elements)
    };

    CK_TILE_HOST static constexpr Kargs MakeKargs(const void* partial_o,
                                                  const void* lse,
                                                  void* o_ptr,
                                                  const void* seqstart_q,
                                                  index_t nhead,
                                                  index_t stride_o_acc,
                                                  index_t nhead_stride_o_acc,
                                                  index_t split_stride_o_acc,
                                                  index_t nhead_stride_lse_acc,
                                                  index_t split_stride_lse_acc,
                                                  index_t stride_o,
                                                  index_t nhead_stride_o)
    {
        return Kargs{reinterpret_cast<const float*>(partial_o),
                     reinterpret_cast<const float*>(lse),
                     o_ptr,
                     reinterpret_cast<const int32_t*>(seqstart_q),
                     nhead,
                     stride_o_acc,
                     nhead_stride_o_acc,
                     split_stride_o_acc,
                     nhead_stride_lse_acc,
                     split_stride_lse_acc,
                     stride_o,
                     nhead_stride_o};
    }

    CK_TILE_HOST static dim3 GridSize(index_t batch, index_t nhead, index_t max_seqlen_q)
    {
        const index_t rows = QueryTailRows_ > 0 ? QueryTailRows_ : max_seqlen_q;
        return dim3(integer_divide_ceil(rows * nhead, kRowsPerBlock), batch);
    }

    CK_TILE_HOST static constexpr dim3 BlockSize() { return dim3(kBlockSize); }

    CK_TILE_HOST static void CheckLaunch(const Kargs& kargs,
                                         index_t batch,
                                         index_t max_seqlen_q,
                                         hipStream_t stream = nullptr)
    {
        auto require = [](bool ok, const char* what) {
            if(!ok)
                throw std::invalid_argument(std::string("qr_tdm_page_tile merge contract: ") +
                                            what);
        };
        int dev_cnt = 0;
        if(hipGetDeviceCount(&dev_cnt) == hipSuccess && dev_cnt > 0)
            require(get_device_name(stream) == "gfx1250", "gfx1250 device required");
        require(kargs.partial_o != nullptr && kargs.lse != nullptr && kargs.o_ptr != nullptr &&
                    kargs.seqstart_q != nullptr,
                "partial_o/lse/o_ptr/seqstart_q must not be null");
        require(batch > 0 && kargs.nhead > 0 && max_seqlen_q > 0,
                "batch/max_seqlen_q/nhead must be positive");
        const index_t rows = QueryTailRows_ > 0 ? QueryTailRows_ : max_seqlen_q;
        require(static_cast<std::int64_t>(rows) * kargs.nhead <=
                    static_cast<std::int64_t>(std::numeric_limits<index_t>::max()),
                "merge (rows * nhead) overflows index_t");
        require(kargs.stride_o_acc >= kHeadDim && kargs.stride_o >= kHeadDim,
                "merge O or workspace row stride smaller than the head dimension");
        require(kargs.split_stride_o_acc > 0 && kargs.split_stride_lse_acc > 0,
                "merge workspace split strides must be positive");
        if(kargs.nhead > 1)
            require(kargs.nhead_stride_o_acc >= kHeadDim && kargs.nhead_stride_lse_acc > 0 &&
                        kargs.nhead_stride_o >= kHeadDim,
                    "merge workspace per-head strides must be positive when nhead > 1");
    }

    // Launch functor for ck_tile::launch_kernel; grids from GridSize().
    CK_TILE_HOST static auto MakeKernel(const Kargs& kargs, dim3 grids)
    {
        return make_kernel<kBlockPerCu, gfx125_t>(
            FmhaBatchPrefillSplitMergeKernel{}, grids, BlockSize(), 0, kargs);
    }

    CK_TILE_HOST static auto MakeCheckedKernel(const Kargs& kargs,
                                               index_t batch,
                                               index_t max_seqlen_q,
                                               hipStream_t stream = nullptr)
    {
        CheckLaunch(kargs, batch, max_seqlen_q, stream);
        return MakeKernel(kargs, GridSize(batch, kargs.nhead, max_seqlen_q));
    }

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return 0; }

    CK_TILE_DEVICE void operator()(Kargs kargs) const
    {
#if defined(__HIP_DEVICE_COMPILE__) && !(defined(__gfx1250__) && !defined(__gfx1250_strict__))
        ignore = kargs;
        __builtin_trap();
#else
        const index_t lane = threadIdx.x % kWaveSize;
        // (query, head) row of this wave in its batch, in the order of the O rows.
        const index_t task  = blockIdx.x * kRowsPerBlock + threadIdx.x / kWaveSize;
        const index_t query = task / kargs.nhead;
        const index_t head  = task % kargs.nhead;
        index_t query_start = kargs.seqstart_q[blockIdx.y];
        index_t seqlen_q    = kargs.seqstart_q[blockIdx.y + 1] - query_start;
        if constexpr(QueryTailRows_ > 0)
        {
            const index_t tail_begin = static_cast<index_t>(static_cast<uint32_t>(seqlen_q) /
                                                            QueryTailRows_ * QueryTailRows_);
            query_start += tail_begin;
            seqlen_q -= tail_begin;
        }
        if(query >= seqlen_q)
            return;
        const index_t row = query_start + query;

        const long_index_t lse_index =
            static_cast<long_index_t>(head) * kargs.nhead_stride_lse_acc + row;
        const float l0      = kargs.lse[lse_index];
        const float l1      = kargs.lse[kargs.split_stride_lse_acc + lse_index];
        const float maximum = fmaxf(l0, l1);
        // An empty split has LSE -inf: do not evaluate -inf minus -inf. Nothing is below -inf, so
        // x <= -inf is x == -inf for every x (NaN included), without -Wfloat-equal.
        constexpr float kMinusInf = -numeric<float>::infinity();
        const float w0            = l0 <= kMinusInf ? 0.0f : expf(l0 - maximum);
        const float w1            = l1 <= kMinusInf ? 0.0f : expf(l1 - maximum);
        const float denominator   = w0 + w1;
        const float inverse       = denominator == 0.0f ? 0.0f : 1.0f / denominator;

        const long_index_t o_index = static_cast<long_index_t>(row) * kargs.stride_o_acc +
                                     static_cast<long_index_t>(head) * kargs.nhead_stride_o_acc;
        const long_index_t o_plane = kargs.split_stride_o_acc;
        ODataType* out             = static_cast<ODataType*>(kargs.o_ptr) +
                         static_cast<long_index_t>(row) * kargs.stride_o +
                         static_cast<long_index_t>(head) * kargs.nhead_stride_o;
        static_for<0, kHeadDim / kWaveSize, 1>{}([&](auto i) {
            const index_t d = lane + decltype(i)::value * kWaveSize;
            const float value =
                (w0 * kargs.partial_o[o_index + d] + w1 * kargs.partial_o[o_plane + o_index + d]) *
                inverse;
            out[d] = type_convert<ODataType>(value);
        });
#endif
    }
};

template <typename ODataType_, index_t HeadDim_, index_t RowsPerHw_ = 1>
struct FmhaBatchPrefillSplitMergeNKernel
{
    using ODataType                           = remove_cvref_t<ODataType_>;
    static constexpr index_t kHeadDim         = HeadDim_;
    static constexpr index_t kWaveSize        = 32;
    static constexpr bool kUseHalfWave        = (kHeadDim % 64 == 0);
    static constexpr index_t kLanesPerRow     = kUseHalfWave ? 16 : kWaveSize;
    static constexpr index_t kHalfWavesPerW   = kWaveSize / kLanesPerRow;
    static constexpr index_t kWavesPerBlock   = 4;
    static constexpr index_t kHalfWavesPerBlk = kWavesPerBlock * kHalfWavesPerW;
    static constexpr index_t kRowsPerHw       = kUseHalfWave ? RowsPerHw_ : 1;
    static constexpr index_t kRowsPerWave     = kHalfWavesPerW * kRowsPerHw;
    static constexpr index_t kRowsPerBlock    = kHalfWavesPerBlk * kRowsPerHw;
    static constexpr index_t kBlockSize       = kWaveSize * kWavesPerBlock;
    static constexpr index_t kBlockPerCu      = 8;
    static_assert(kHeadDim % kWaveSize == 0, "each lane merges whole columns");
    static_assert(kRowsPerHw == 1 || kRowsPerHw == 2, "RowsPerHw_ must be 1 or 2");

    struct Kargs
    {
        const float* __restrict__ partial_o;
        const float* __restrict__ lse;
        void* __restrict__ o_ptr;
        const int32_t* __restrict__ seqstart_q;
        index_t nhead;
        index_t num_splits;
        index_t ws_seq_stride;
        index_t q_row_limit; // 0 = full seqlen_q; > 0 = merge [0, min(seqlen_q, q_row_limit))
        index_t stride_o_acc;
        index_t nhead_stride_o_acc;
        long_index_t split_stride_o_acc;
        long_index_t nhead_stride_lse_acc;
        long_index_t split_stride_lse_acc;
        index_t stride_o;
        index_t nhead_stride_o;
    };

    CK_TILE_HOST static dim3 GridSize(index_t batch, index_t nhead, index_t merge_rows)
    {
        return dim3(nhead, integer_divide_ceil(merge_rows, kRowsPerBlock), batch);
    }

    CK_TILE_HOST static constexpr dim3 BlockSize() { return dim3(kBlockSize); }

    CK_TILE_HOST static void CheckLaunch(const Kargs& kargs,
                                         index_t batch,
                                         index_t merge_rows,
                                         hipStream_t stream = nullptr)
    {
        int dev_cnt = 0;
        if(hipGetDeviceCount(&dev_cnt) == hipSuccess && dev_cnt > 0 &&
           get_device_name(stream) != "gfx1250")
            throw std::invalid_argument(
                "qr_tdm_page_tile SplitMergeNKernel: gfx1250 device required");
        if(kargs.partial_o == nullptr || kargs.lse == nullptr || kargs.o_ptr == nullptr ||
           kargs.seqstart_q == nullptr)
            throw std::invalid_argument("qr_tdm_page_tile SplitMergeNKernel: null pointer");
        if(batch <= 0 || merge_rows <= 0 || kargs.nhead <= 0 || kargs.num_splits < 2 ||
           kargs.q_row_limit < 0 || kargs.ws_seq_stride < merge_rows)
            throw std::invalid_argument("qr_tdm_page_tile SplitMergeNKernel: invalid dimensions");
        if(batch > 65535 || integer_divide_ceil(merge_rows, kRowsPerBlock) > 65535)
            throw std::invalid_argument(
                "qr_tdm_page_tile SplitMergeNKernel: 3D grid (y/z) exceeds 65535");
        if(static_cast<std::int64_t>(merge_rows) * kargs.nhead >
           static_cast<std::int64_t>(std::numeric_limits<index_t>::max()))
            throw std::invalid_argument(
                "qr_tdm_page_tile SplitMergeNKernel: merge (merge_rows * nhead) overflows index_t");
        if(kargs.stride_o_acc < kHeadDim || kargs.stride_o < kHeadDim ||
           kargs.split_stride_o_acc <= 0 || kargs.split_stride_lse_acc <= 0)
            throw std::invalid_argument("qr_tdm_page_tile SplitMergeNKernel: invalid strides");
        if(kargs.nhead > 1 && (kargs.nhead_stride_o_acc < kHeadDim ||
                               kargs.nhead_stride_lse_acc <= 0 || kargs.nhead_stride_o < kHeadDim))
            throw std::invalid_argument(
                "qr_tdm_page_tile SplitMergeNKernel: invalid per-head strides when nhead > 1");
    }

    CK_TILE_HOST static auto MakeCheckedKernel(const Kargs& kargs,
                                               index_t batch,
                                               index_t merge_rows,
                                               hipStream_t stream = nullptr)
    {
        CheckLaunch(kargs, batch, merge_rows, stream);
        return make_kernel<kBlockPerCu, gfx125_t>(FmhaBatchPrefillSplitMergeNKernel{},
                                                  GridSize(batch, kargs.nhead, merge_rows),
                                                  BlockSize(),
                                                  0,
                                                  kargs);
    }

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return 0; }

    using f32x4_t  = float __attribute__((ext_vector_type(4)));
    using bf16x4_v = __bf16 __attribute__((ext_vector_type(4)));
    struct alignas(4 * sizeof(ODataType)) OutVec4
    {
        ODataType v[4];
    };

    CK_TILE_DEVICE static bool is_active_lse(float x)
    {
        // Only -inf denotes an empty/fully-masked split; NaN stays active so it propagates.
        return !(x <= -numeric<float>::infinity());
    }

    CK_TILE_DEVICE static float nan_propagating_max(float a, float b)
    {
#if defined(__HIP_DEVICE_COMPILE__)
        return __builtin_elementwise_maximum(a, b);
#else
        return (a != a || b != b) ? (a + b) : (a > b ? a : b);
#endif
    }

    CK_TILE_DEVICE static float fast_exp_f32(float x)
    {
        constexpr float kLog2E = 1.4426950408889634074f;
        return __builtin_amdgcn_exp2f(x * kLog2E);
    }

    CK_TILE_DEVICE static float fast_rcp_f32(float x)
    {
        // denom is strictly in [1.0f, num_splits] whenever max_lse > -inf (at least one split has
        // ls == max_lse => w == 1.0f), so 1 Newton-Raphson refinement reaches full FP32 accuracy.
        const float r = __builtin_amdgcn_rcpf(x);
        return r * __builtin_fmaf(-x, r, 2.0f);
    }

    CK_TILE_DEVICE static f32x4_t LoadVec4(const float* p)
    {
        f32x4_t v;
        __builtin_memcpy(&v, __builtin_assume_aligned(p, alignof(f32x4_t)), sizeof(v));
        return v;
    }

    CK_TILE_DEVICE static void StoreVec4(ODataType* dst, f32x4_t acc)
    {
        if constexpr(std::is_same_v<ODataType, bf16_t>)
        {
            const bf16x4_v v{static_cast<__bf16>(acc[0]),
                             static_cast<__bf16>(acc[1]),
                             static_cast<__bf16>(acc[2]),
                             static_cast<__bf16>(acc[3])};
            __builtin_memcpy(__builtin_assume_aligned(dst, alignof(bf16x4_v)), &v, sizeof(v));
            return;
        }
        const OutVec4 ov{{type_convert<ODataType>(acc[0]),
                          type_convert<ODataType>(acc[1]),
                          type_convert<ODataType>(acc[2]),
                          type_convert<ODataType>(acc[3])}};
        __builtin_memcpy(__builtin_assume_aligned(dst, alignof(OutVec4)), &ov, sizeof(ov));
    }

    template <index_t kSplits>
    CK_TILE_DEVICE static void MergeFixedVec4(const Kargs& kargs,
                                              index_t wave_q0,
                                              index_t hw_in_w,
                                              index_t bound,
                                              index_t q_beg,
                                              index_t b,
                                              index_t head,
                                              index_t sub_lane,
                                              bool po_vec4,
                                              bool out_vec4)
    {
        constexpr float kMinusInf    = -numeric<float>::infinity();
        constexpr index_t kVec4Count = kHeadDim / (kLanesPerRow * 4);
        const index_t q_start        = wave_q0 + hw_in_w * kRowsPerHw;
        if(q_start >= bound)
            return;

        if constexpr(kRowsPerHw == 1)
        {
            float ls[kSplits];
            if(wave_q0 + 2 <= bound)
            {
                const long_index_t lbase_w =
                    static_cast<long_index_t>(head) * kargs.nhead_stride_lse_acc +
                    static_cast<long_index_t>(b) * kargs.ws_seq_stride + wave_q0;
                static_for<0, kSplits, 1>{}([&](auto s) {
                    const float* const lp = kargs.lse + s * kargs.split_stride_lse_acc + lbase_w;
                    const float v0        = lp[0];
                    const float v1        = lp[1];
                    ls[s]                 = (hw_in_w == 0) ? v0 : v1;
                });
            }
            else
            {
                const long_index_t lbase =
                    static_cast<long_index_t>(head) * kargs.nhead_stride_lse_acc +
                    static_cast<long_index_t>(b) * kargs.ws_seq_stride + q_start;
                static_for<0, kSplits, 1>{}(
                    [&](auto s) { ls[s] = kargs.lse[s * kargs.split_stride_lse_acc + lbase]; });
            }

            float max_lse = kMinusInf;
            bool all_act  = true;
            static_for<0, kSplits, 1>{}([&](auto s) {
                max_lse = nan_propagating_max(max_lse, ls[s]);
                all_act = all_act && is_active_lse(ls[s]);
            });

            float sc[kSplits];
            float denom = 0.0f;
            if(is_active_lse(max_lse))
            {
                static_for<0, kSplits, 1>{}([&](auto s) {
                    const float w = is_active_lse(ls[s]) ? fast_exp_f32(ls[s] - max_lse) : 0.0f;
                    sc[s]         = w;
                    denom += w;
                });
                const float inv = (denom == 0.0f) ? 0.0f : fast_rcp_f32(denom);
                static_for<0, kSplits, 1>{}([&](auto s) { sc[s] *= inv; });
            }
            else
                static_for<0, kSplits, 1>{}([&](auto s) { sc[s] = 0.0f; });

            const index_t ws_row     = b * kargs.ws_seq_stride + q_start;
            const long_index_t obase = static_cast<long_index_t>(ws_row) * kargs.stride_o_acc +
                                       static_cast<long_index_t>(head) * kargs.nhead_stride_o_acc;
            ODataType* const out = static_cast<ODataType*>(kargs.o_ptr) +
                                   static_cast<long_index_t>(q_beg + q_start) * kargs.stride_o +
                                   static_cast<long_index_t>(head) * kargs.nhead_stride_o;

            static_for<0, kVec4Count, 1>{}([&](auto vi) {
                const index_t d0 = (sub_lane + decltype(vi)::value * kLanesPerRow) * 4;
                f32x4_t acc{0.0f, 0.0f, 0.0f, 0.0f};
                if(all_act && po_vec4)
                {
                    f32x4_t po[kSplits];
                    static_for<0, kSplits, 1>{}([&](auto s) {
                        po[s] =
                            LoadVec4(kargs.partial_o + s * kargs.split_stride_o_acc + obase + d0);
                    });
                    acc = f32x4_t{
                        sc[0] * po[0][0], sc[0] * po[0][1], sc[0] * po[0][2], sc[0] * po[0][3]};
                    static_for<1, kSplits, 1>{}([&](auto s) {
                        acc[0] = __builtin_fmaf(sc[s], po[s][0], acc[0]);
                        acc[1] = __builtin_fmaf(sc[s], po[s][1], acc[1]);
                        acc[2] = __builtin_fmaf(sc[s], po[s][2], acc[2]);
                        acc[3] = __builtin_fmaf(sc[s], po[s][3], acc[3]);
                    });
                }
                else if(is_active_lse(max_lse))
                {
                    static_for<0, kSplits, 1>{}([&](auto s) {
                        if(is_active_lse(ls[s]))
                        {
                            const float* const p =
                                kargs.partial_o + s * kargs.split_stride_o_acc + obase + d0;
                            if(po_vec4)
                            {
                                const f32x4_t v = LoadVec4(p);
                                acc[0]          = __builtin_fmaf(sc[s], v[0], acc[0]);
                                acc[1]          = __builtin_fmaf(sc[s], v[1], acc[1]);
                                acc[2]          = __builtin_fmaf(sc[s], v[2], acc[2]);
                                acc[3]          = __builtin_fmaf(sc[s], v[3], acc[3]);
                            }
                            else
                            {
                                acc[0] = __builtin_fmaf(sc[s], p[0], acc[0]);
                                acc[1] = __builtin_fmaf(sc[s], p[1], acc[1]);
                                acc[2] = __builtin_fmaf(sc[s], p[2], acc[2]);
                                acc[3] = __builtin_fmaf(sc[s], p[3], acc[3]);
                            }
                        }
                    });
                }
                if(out_vec4)
                    StoreVec4(out + d0, acc);
                else
                {
                    out[d0 + 0] = type_convert<ODataType>(acc[0]);
                    out[d0 + 1] = type_convert<ODataType>(acc[1]);
                    out[d0 + 2] = type_convert<ODataType>(acc[2]);
                    out[d0 + 3] = type_convert<ODataType>(acc[3]);
                }
            });
            return;
        }

        // kRowsPerHw == 2
        if(wave_q0 + 4 <= bound && po_vec4 && out_vec4)
        {
            float ls[2][kSplits];
            const long_index_t lbase_w =
                static_cast<long_index_t>(head) * kargs.nhead_stride_lse_acc +
                static_cast<long_index_t>(b) * kargs.ws_seq_stride + wave_q0;
            static_for<0, kSplits, 1>{}([&](auto s) {
                const float* const lp = kargs.lse + s * kargs.split_stride_lse_acc + lbase_w;
                const float v0        = lp[0];
                const float v1        = lp[1];
                const float v2        = lp[2];
                const float v3        = lp[3];
                ls[0][s]              = (hw_in_w == 0) ? v0 : v2;
                ls[1][s]              = (hw_in_w == 0) ? v1 : v3;
            });

            float sc[2][kSplits];
            bool aa[2], any[2];
            static_for<0, 2, 1>{}([&](auto r) {
                float m = kMinusInf;
                bool a  = true;
                static_for<0, kSplits, 1>{}([&](auto s) {
                    m = nan_propagating_max(m, ls[r][s]);
                    a = a && is_active_lse(ls[r][s]);
                });
                aa[r]       = a;
                any[r]      = is_active_lse(m);
                float denom = 0.0f;
                if(any[r])
                {
                    static_for<0, kSplits, 1>{}([&](auto s) {
                        const float w = is_active_lse(ls[r][s]) ? fast_exp_f32(ls[r][s] - m) : 0.0f;
                        sc[r][s]      = w;
                        denom += w;
                    });
                    const float inv = (denom == 0.0f) ? 0.0f : fast_rcp_f32(denom);
                    static_for<0, kSplits, 1>{}([&](auto s) { sc[r][s] *= inv; });
                }
                else
                    static_for<0, kSplits, 1>{}([&](auto s) { sc[r][s] = 0.0f; });
            });

            const long_index_t ws0 = static_cast<long_index_t>(b) * kargs.ws_seq_stride + q_start;
            const long_index_t ob0 = ws0 * kargs.stride_o_acc +
                                     static_cast<long_index_t>(head) * kargs.nhead_stride_o_acc;
            const long_index_t ob1 = ob0 + kargs.stride_o_acc;
            ODataType* const out0  = static_cast<ODataType*>(kargs.o_ptr) +
                                    static_cast<long_index_t>(q_beg + q_start) * kargs.stride_o +
                                    static_cast<long_index_t>(head) * kargs.nhead_stride_o;
            ODataType* const out1 = out0 + kargs.stride_o;

            static_for<0, kVec4Count, 1>{}([&](auto vi) {
                const index_t col = (sub_lane + decltype(vi)::value * kLanesPerRow) * 4;
                if(aa[0] && aa[1])
                {
                    if constexpr(kSplits <= 3)
                    {
                        f32x4_t p0[kSplits], p1[kSplits];
                        static_for<0, kSplits, 1>{}([&](auto s) {
                            const float* bs = kargs.partial_o + s * kargs.split_stride_o_acc + col;
                            p0[s]           = LoadVec4(bs + ob0);
                            p1[s]           = LoadVec4(bs + ob1);
                        });
                        f32x4_t a0{sc[0][0] * p0[0][0],
                                   sc[0][0] * p0[0][1],
                                   sc[0][0] * p0[0][2],
                                   sc[0][0] * p0[0][3]};
                        f32x4_t a1{sc[1][0] * p1[0][0],
                                   sc[1][0] * p1[0][1],
                                   sc[1][0] * p1[0][2],
                                   sc[1][0] * p1[0][3]};
                        static_for<1, kSplits, 1>{}([&](auto s) {
                            a0[0] = __builtin_fmaf(sc[0][s], p0[s][0], a0[0]);
                            a0[1] = __builtin_fmaf(sc[0][s], p0[s][1], a0[1]);
                            a0[2] = __builtin_fmaf(sc[0][s], p0[s][2], a0[2]);
                            a0[3] = __builtin_fmaf(sc[0][s], p0[s][3], a0[3]);
                            a1[0] = __builtin_fmaf(sc[1][s], p1[s][0], a1[0]);
                            a1[1] = __builtin_fmaf(sc[1][s], p1[s][1], a1[1]);
                            a1[2] = __builtin_fmaf(sc[1][s], p1[s][2], a1[2]);
                            a1[3] = __builtin_fmaf(sc[1][s], p1[s][3], a1[3]);
                        });
                        StoreVec4(out0 + col, a0);
                        StoreVec4(out1 + col, a1);
                    }
                    else
                    {
                        static_for<0, 2, 1>{}([&](auto r) {
                            const long_index_t ob = (decltype(r)::value == 0) ? ob0 : ob1;
                            f32x4_t po[kSplits];
                            static_for<0, kSplits, 1>{}([&](auto s) {
                                po[s] = LoadVec4(kargs.partial_o + s * kargs.split_stride_o_acc +
                                                 ob + col);
                            });
                            f32x4_t a{sc[r][0] * po[0][0],
                                      sc[r][0] * po[0][1],
                                      sc[r][0] * po[0][2],
                                      sc[r][0] * po[0][3]};
                            static_for<1, kSplits, 1>{}([&](auto s) {
                                a[0] = __builtin_fmaf(sc[r][s], po[s][0], a[0]);
                                a[1] = __builtin_fmaf(sc[r][s], po[s][1], a[1]);
                                a[2] = __builtin_fmaf(sc[r][s], po[s][2], a[2]);
                                a[3] = __builtin_fmaf(sc[r][s], po[s][3], a[3]);
                            });
                            StoreVec4(((decltype(r)::value == 0) ? out0 : out1) + col, a);
                        });
                    }
                }
                else
                {
                    static_for<0, 2, 1>{}([&](auto r) {
                        const long_index_t ob = (decltype(r)::value == 0) ? ob0 : ob1;
                        f32x4_t a{0.0f, 0.0f, 0.0f, 0.0f};
                        if(any[r])
                        {
                            static_for<0, kSplits, 1>{}([&](auto s) {
                                if(is_active_lse(ls[r][s]))
                                {
                                    const f32x4_t v = LoadVec4(
                                        kargs.partial_o + s * kargs.split_stride_o_acc + ob + col);
                                    a[0] = __builtin_fmaf(sc[r][s], v[0], a[0]);
                                    a[1] = __builtin_fmaf(sc[r][s], v[1], a[1]);
                                    a[2] = __builtin_fmaf(sc[r][s], v[2], a[2]);
                                    a[3] = __builtin_fmaf(sc[r][s], v[3], a[3]);
                                }
                            });
                        }
                        StoreVec4(((decltype(r)::value == 0) ? out0 : out1) + col, a);
                    });
                }
            });
            return;
        }

        // Tail / unaligned fallback for R=2
        const index_t n_valid = min(index_t{2}, bound - q_start);
        for(index_t r = 0; r < n_valid; ++r)
        {
            const index_t query  = q_start + r;
            const index_t ws_row = b * kargs.ws_seq_stride + query;
            const long_index_t lbase =
                static_cast<long_index_t>(head) * kargs.nhead_stride_lse_acc + ws_row;
            const long_index_t obase = static_cast<long_index_t>(ws_row) * kargs.stride_o_acc +
                                       static_cast<long_index_t>(head) * kargs.nhead_stride_o_acc;
            float ls[kSplits];
            float max_lse = kMinusInf;
            static_for<0, kSplits, 1>{}([&](auto s) {
                ls[s]   = kargs.lse[s * kargs.split_stride_lse_acc + lbase];
                max_lse = nan_propagating_max(max_lse, ls[s]);
            });
            float sc[kSplits];
            float denom = 0.0f;
            if(is_active_lse(max_lse))
            {
                static_for<0, kSplits, 1>{}([&](auto s) {
                    const float w = is_active_lse(ls[s]) ? fast_exp_f32(ls[s] - max_lse) : 0.0f;
                    sc[s]         = w;
                    denom += w;
                });
                const float inv = (denom == 0.0f) ? 0.0f : fast_rcp_f32(denom);
                static_for<0, kSplits, 1>{}([&](auto s) { sc[s] *= inv; });
            }
            else
                static_for<0, kSplits, 1>{}([&](auto s) { sc[s] = 0.0f; });

            ODataType* const out = static_cast<ODataType*>(kargs.o_ptr) +
                                   static_cast<long_index_t>(q_beg + query) * kargs.stride_o +
                                   static_cast<long_index_t>(head) * kargs.nhead_stride_o;
            static_for<0, kVec4Count, 1>{}([&](auto vi) {
                const index_t d0 = (sub_lane + decltype(vi)::value * kLanesPerRow) * 4;
                f32x4_t acc{0.0f, 0.0f, 0.0f, 0.0f};
                if(is_active_lse(max_lse))
                {
                    static_for<0, kSplits, 1>{}([&](auto s) {
                        if(is_active_lse(ls[s]))
                        {
                            const float* const p =
                                kargs.partial_o + s * kargs.split_stride_o_acc + obase + d0;
                            if(po_vec4)
                            {
                                const f32x4_t v = LoadVec4(p);
                                acc[0]          = __builtin_fmaf(sc[s], v[0], acc[0]);
                                acc[1]          = __builtin_fmaf(sc[s], v[1], acc[1]);
                                acc[2]          = __builtin_fmaf(sc[s], v[2], acc[2]);
                                acc[3]          = __builtin_fmaf(sc[s], v[3], acc[3]);
                            }
                            else
                            {
                                acc[0] = __builtin_fmaf(sc[s], p[0], acc[0]);
                                acc[1] = __builtin_fmaf(sc[s], p[1], acc[1]);
                                acc[2] = __builtin_fmaf(sc[s], p[2], acc[2]);
                                acc[3] = __builtin_fmaf(sc[s], p[3], acc[3]);
                            }
                        }
                    });
                }
                if(out_vec4)
                    StoreVec4(out + d0, acc);
                else
                {
                    out[d0 + 0] = type_convert<ODataType>(acc[0]);
                    out[d0 + 1] = type_convert<ODataType>(acc[1]);
                    out[d0 + 2] = type_convert<ODataType>(acc[2]);
                    out[d0 + 3] = type_convert<ODataType>(acc[3]);
                }
            });
        }
    }

    CK_TILE_DEVICE static void MergeGenericHalfWave(const Kargs& kargs,
                                                    index_t q_start,
                                                    index_t bound,
                                                    index_t q_beg,
                                                    index_t b,
                                                    index_t head,
                                                    index_t sub_lane,
                                                    bool po_vec4,
                                                    bool out_vec4)
    {
        constexpr float kMinusInf    = -numeric<float>::infinity();
        constexpr index_t kVec4Count = kHeadDim / (kLanesPerRow * 4);
        const index_t n_valid        = min(kRowsPerHw, bound - q_start);
        for(index_t r = 0; r < n_valid; ++r)
        {
            const index_t query  = q_start + r;
            const index_t ws_row = b * kargs.ws_seq_stride + query;
            const long_index_t lbase =
                static_cast<long_index_t>(head) * kargs.nhead_stride_lse_acc + ws_row;
            const long_index_t obase = static_cast<long_index_t>(ws_row) * kargs.stride_o_acc +
                                       static_cast<long_index_t>(head) * kargs.nhead_stride_o_acc;
            float max_lse = kMinusInf;
            for(index_t s = 0; s < kargs.num_splits; ++s)
                max_lse = nan_propagating_max(max_lse,
                                              kargs.lse[s * kargs.split_stride_lse_acc + lbase]);
            float denom = 0.0f;
            array<f32x4_t, kVec4Count> acc{};
            static_for<0, kVec4Count, 1>{}(
                [&](auto vi) { acc(vi) = f32x4_t{0.0f, 0.0f, 0.0f, 0.0f}; });
            if(is_active_lse(max_lse))
            {
                for(index_t s = 0; s < kargs.num_splits; ++s)
                {
                    const float ls = kargs.lse[s * kargs.split_stride_lse_acc + lbase];
                    if(is_active_lse(ls))
                    {
                        const float w = fast_exp_f32(ls - max_lse);
                        denom += w;
                        const float* const po_s =
                            kargs.partial_o + s * kargs.split_stride_o_acc + obase;
                        static_for<0, kVec4Count, 1>{}([&](auto vi) {
                            const index_t d0 = (sub_lane + decltype(vi)::value * kLanesPerRow) * 4;
                            if(po_vec4)
                            {
                                const f32x4_t v = LoadVec4(po_s + d0);
                                acc(vi)[0]      = __builtin_fmaf(w, v[0], acc(vi)[0]);
                                acc(vi)[1]      = __builtin_fmaf(w, v[1], acc(vi)[1]);
                                acc(vi)[2]      = __builtin_fmaf(w, v[2], acc(vi)[2]);
                                acc(vi)[3]      = __builtin_fmaf(w, v[3], acc(vi)[3]);
                            }
                            else
                            {
                                acc(vi)[0] = __builtin_fmaf(w, po_s[d0 + 0], acc(vi)[0]);
                                acc(vi)[1] = __builtin_fmaf(w, po_s[d0 + 1], acc(vi)[1]);
                                acc(vi)[2] = __builtin_fmaf(w, po_s[d0 + 2], acc(vi)[2]);
                                acc(vi)[3] = __builtin_fmaf(w, po_s[d0 + 3], acc(vi)[3]);
                            }
                        });
                    }
                }
            }
            const float inv = (denom == 0.0f) ? 0.0f : fast_rcp_f32(denom);
            ODataType* out  = static_cast<ODataType*>(kargs.o_ptr) +
                             static_cast<long_index_t>(q_beg + query) * kargs.stride_o +
                             static_cast<long_index_t>(head) * kargs.nhead_stride_o;
            static_for<0, kVec4Count, 1>{}([&](auto vi) {
                const index_t d0 = (sub_lane + decltype(vi)::value * kLanesPerRow) * 4;
                f32x4_t scaled{
                    acc(vi)[0] * inv, acc(vi)[1] * inv, acc(vi)[2] * inv, acc(vi)[3] * inv};
                if(out_vec4)
                    StoreVec4(out + d0, scaled);
                else
                {
                    out[d0 + 0] = type_convert<ODataType>(scaled[0]);
                    out[d0 + 1] = type_convert<ODataType>(scaled[1]);
                    out[d0 + 2] = type_convert<ODataType>(scaled[2]);
                    out[d0 + 3] = type_convert<ODataType>(scaled[3]);
                }
            });
        }
    }

    CK_TILE_DEVICE void operator()(Kargs kargs) const
    {
#if defined(__HIP_DEVICE_COMPILE__) && !(defined(__gfx1250__) && !defined(__gfx1250_strict__))
        ignore = kargs;
        __builtin_trap();
#else
        const index_t sub_lane = threadIdx.x % kLanesPerRow;
        const index_t wave_id =
            __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x / kWaveSize));
        const index_t hw_in_w = (threadIdx.x / kLanesPerRow) % kHalfWavesPerW;
        const index_t head    = blockIdx.x;
        const index_t q_blk   = blockIdx.y;
        const index_t b       = blockIdx.z;
        const index_t q_beg   = kargs.seqstart_q[b];
        const index_t seq_q   = kargs.seqstart_q[b + 1] - q_beg;
        const index_t bound   = kargs.q_row_limit > 0 ? min(seq_q, kargs.q_row_limit) : seq_q;
        const index_t wave_q0 = q_blk * kRowsPerBlock + wave_id * kRowsPerWave;
        if(wave_q0 >= bound)
            return;

        if constexpr(kUseHalfWave)
        {
            const bool po_vec4 =
                ((reinterpret_cast<std::uintptr_t>(kargs.partial_o) & 15u) == 0u) &&
                ((kargs.stride_o_acc & 3) == 0) && ((kargs.nhead_stride_o_acc & 3) == 0) &&
                ((kargs.split_stride_o_acc & 3) == 0);
            const bool out_vec4 = (sizeof(ODataType) == 2 || sizeof(ODataType) == 4) &&
                                  ((reinterpret_cast<std::uintptr_t>(kargs.o_ptr) &
                                    (4u * sizeof(ODataType) - 1u)) == 0u) &&
                                  ((kargs.stride_o & 3) == 0) && ((kargs.nhead_stride_o & 3) == 0);
            switch(kargs.num_splits)
            {
            case 2:
                MergeFixedVec4<2>(
                    kargs, wave_q0, hw_in_w, bound, q_beg, b, head, sub_lane, po_vec4, out_vec4);
                return;
            case 3:
                MergeFixedVec4<3>(
                    kargs, wave_q0, hw_in_w, bound, q_beg, b, head, sub_lane, po_vec4, out_vec4);
                return;
            case 4:
                MergeFixedVec4<4>(
                    kargs, wave_q0, hw_in_w, bound, q_beg, b, head, sub_lane, po_vec4, out_vec4);
                return;
            case 5:
                MergeFixedVec4<5>(
                    kargs, wave_q0, hw_in_w, bound, q_beg, b, head, sub_lane, po_vec4, out_vec4);
                return;
            case 6:
                MergeFixedVec4<6>(
                    kargs, wave_q0, hw_in_w, bound, q_beg, b, head, sub_lane, po_vec4, out_vec4);
                return;
            default: break;
            }
            const index_t q_start = wave_q0 + hw_in_w * kRowsPerHw;
            if(q_start < bound)
                MergeGenericHalfWave(
                    kargs, q_start, bound, q_beg, b, head, sub_lane, po_vec4, out_vec4);
            return;
        }

        // Non-half-wave fallback (kHeadDim % 64 != 0)
        const index_t query = wave_q0;
        if(query >= bound)
            return;
        const index_t lane    = sub_lane;
        const index_t out_row = q_beg + query;
        const index_t ws_row  = b * kargs.ws_seq_stride + query;
        const long_index_t lbase =
            static_cast<long_index_t>(head) * kargs.nhead_stride_lse_acc + ws_row;
        const long_index_t obase = static_cast<long_index_t>(ws_row) * kargs.stride_o_acc +
                                   static_cast<long_index_t>(head) * kargs.nhead_stride_o_acc;
        constexpr float kMinusInf = -numeric<float>::infinity();
        float max_lse             = kMinusInf;
        for(index_t s = 0; s < kargs.num_splits; ++s)
            max_lse =
                nan_propagating_max(max_lse, kargs.lse[s * kargs.split_stride_lse_acc + lbase]);
        float denom = 0.0f;
        array<float, kHeadDim / kWaveSize> acc{};
        static_for<0, kHeadDim / kWaveSize, 1>{}([&](auto i) { acc(i) = 0.0f; });
        if(is_active_lse(max_lse))
        {
            for(index_t s = 0; s < kargs.num_splits; ++s)
            {
                const float ls = kargs.lse[s * kargs.split_stride_lse_acc + lbase];
                if(is_active_lse(ls))
                {
                    const float w = fast_exp_f32(ls - max_lse);
                    denom += w;
                    const float* const po_s =
                        kargs.partial_o + s * kargs.split_stride_o_acc + obase;
                    static_for<0, kHeadDim / kWaveSize, 1>{}([&](auto i) {
                        const index_t d = lane + decltype(i)::value * kWaveSize;
                        acc(i)          = __builtin_fmaf(w, po_s[d], acc[i]);
                    });
                }
            }
        }
        const float inv = (denom == 0.0f) ? 0.0f : fast_rcp_f32(denom);
        ODataType* out  = static_cast<ODataType*>(kargs.o_ptr) +
                         static_cast<long_index_t>(out_row) * kargs.stride_o +
                         static_cast<long_index_t>(head) * kargs.nhead_stride_o;
        static_for<0, kHeadDim / kWaveSize, 1>{}([&](auto i) {
            const index_t d = lane + decltype(i)::value * kWaveSize;
            out[d]          = type_convert<ODataType>(acc[i] * inv);
        });
#endif
    }
};

} // namespace ck_tile
