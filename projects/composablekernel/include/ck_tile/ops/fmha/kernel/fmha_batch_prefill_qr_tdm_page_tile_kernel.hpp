// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/ops/epilogue/default_2d_epilogue.hpp"
#include "ck_tile/ops/fmha/block/block_dropout.hpp"
#include "ck_tile/ops/fmha/block/block_masking.hpp"
#include "ck_tile/ops/fmha/block/block_position_encoding.hpp"
#include "ck_tile/ops/fmha/detail/fmha_fwd_topology_override.hpp"
#include "ck_tile/ops/fmha/kernel/fmha_batch_prefill_kernel.hpp"
#include "ck_tile/ops/fmha/kernel/fmha_batch_prefill_qr_tdm_page_tile_window.hpp"
#include "ck_tile/ops/fmha/kernel/fmha_batch_prefill_split_merge_kernel.hpp"
#include "ck_tile/ops/fmha/kernel/fmha_fwd_workgroup_mapping.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_problem.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_batch_prefill_pipeline_qr_ks_vs_tdm_sched_page_tile.hpp"
#include "ck_tile/ops/fmha/pipeline/tile_fmha_shape.hpp"
#include "ck_tile/ops/fmha/pipeline/tile_fmha_traits.hpp"
#include "ck_tile/host/device_prop.hpp"
#include "ck_tile/host/kernel_launch.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace ck_tile {

namespace detail {

struct ScopedHipDeviceGuard
{
    int prev_dev  = -1;
    bool switched = false;

    CK_TILE_HOST explicit ScopedHipDeviceGuard(int target_dev)
    {
        if(target_dev < 0)
            return;
        if(hipGetDevice(&prev_dev) == hipSuccess && prev_dev != target_dev)
        {
            if(hipSetDevice(target_dev) != hipSuccess)
                throw std::invalid_argument(
                    "qr_tdm_page_tile launch contract: hipSetDevice failed for split workspace");
            switched = true;
        }
    }
    CK_TILE_HOST ~ScopedHipDeviceGuard()
    {
        if(switched && prev_dev >= 0)
            (void)hipSetDevice(prev_dev);
    }
    ScopedHipDeviceGuard(const ScopedHipDeviceGuard&)            = delete;
    ScopedHipDeviceGuard& operator=(const ScopedHipDeviceGuard&) = delete;
};

struct FmhaBatchPrefillSplitWorkspaceSlot
{
    int dev              = -1;
    float* ptr           = nullptr;
    std::size_t cap      = 0;
    hipStream_t stream   = nullptr;
    hipEvent_t ready_ev  = nullptr;
    bool has_recorded_ev = false;
    bool in_host_use     = false;
};

inline std::mutex& GetFmhaBatchPrefillSplitWorkspaceMutex()
{
    static std::mutex s_mu;
    return s_mu;
}

inline std::vector<FmhaBatchPrefillSplitWorkspaceSlot>& GetFmhaBatchPrefillSplitWorkspaceSlots()
{
    static std::vector<FmhaBatchPrefillSplitWorkspaceSlot> s_slots;
    return s_slots;
}

// Devices that have observed more than one concurrent/distinct stream on the internal split
// workspace pool. Single-stream devices rely on strict HIP stream FIFO ordering and omit the
// per-launch hipEventRecord GPU AQL barrier (~3.2 us on gfx1250); as soon as a second stream
// touches the device, cross-stream event tracking activates and slots without a recorded event
// are never reclaimed by another stream.
inline std::vector<int>& GetFmhaBatchPrefillSplitWorkspaceMultiStreamDevs()
{
    static std::vector<int> s_devs;
    return s_devs;
}

inline bool IsFmhaBatchPrefillSplitWorkspaceMultiStreamDev(int dev)
{
    const auto& devs = GetFmhaBatchPrefillSplitWorkspaceMultiStreamDevs();
    for(int d : devs)
    {
        if(d == dev)
            return true;
    }
    return false;
}

inline void MarkFmhaBatchPrefillSplitWorkspaceMultiStreamDev(int dev)
{
    if(!IsFmhaBatchPrefillSplitWorkspaceMultiStreamDev(dev))
        GetFmhaBatchPrefillSplitWorkspaceMultiStreamDevs().push_back(dev);
}

struct FmhaBatchPrefillSplitWorkspaceLease
{
    std::size_t slot_index = static_cast<std::size_t>(-1);
    hipStream_t stream     = nullptr;
    float* ptr             = nullptr;
    bool active            = false;

    FmhaBatchPrefillSplitWorkspaceLease() = default;
    FmhaBatchPrefillSplitWorkspaceLease(std::size_t idx, hipStream_t s, float* p)
        : slot_index(idx), stream(s), ptr(p), active(true)
    {
    }
    FmhaBatchPrefillSplitWorkspaceLease(const FmhaBatchPrefillSplitWorkspaceLease&) = delete;
    FmhaBatchPrefillSplitWorkspaceLease&
    operator=(const FmhaBatchPrefillSplitWorkspaceLease&) = delete;
    FmhaBatchPrefillSplitWorkspaceLease(FmhaBatchPrefillSplitWorkspaceLease&& o) noexcept
        : slot_index(o.slot_index), stream(o.stream), ptr(o.ptr), active(o.active)
    {
        o.active = false;
    }
    FmhaBatchPrefillSplitWorkspaceLease& operator=(FmhaBatchPrefillSplitWorkspaceLease&& o) noexcept
    {
        if(this != &o)
        {
            ReleaseNoThrow();
            slot_index = o.slot_index;
            stream     = o.stream;
            ptr        = o.ptr;
            active     = o.active;
            o.active   = false;
        }
        return *this;
    }
    ~FmhaBatchPrefillSplitWorkspaceLease() { ReleaseNoThrow(); }

    void Release()
    {
        if(!active)
            return;
        active            = false;
        auto& mu          = GetFmhaBatchPrefillSplitWorkspaceMutex();
        auto& slots       = GetFmhaBatchPrefillSplitWorkspaceSlots();
        hipError_t ev_err = hipSuccess;
        {
            std::lock_guard<std::mutex> lock(mu);
            auto& slot = slots[slot_index];
            if(IsFmhaBatchPrefillSplitWorkspaceMultiStreamDev(slot.dev))
            {
                if(slot.ready_ev == nullptr)
                {
                    ScopedHipDeviceGuard dev_guard(slot.dev);
                    ev_err = hipEventCreateWithFlags(&slot.ready_ev, hipEventDisableTiming);
                }
                if(ev_err == hipSuccess && slot.ready_ev != nullptr)
                {
                    ev_err               = hipEventRecord(slot.ready_ev, stream);
                    slot.has_recorded_ev = (ev_err == hipSuccess);
                }
            }
            else
            {
                slot.has_recorded_ev = false;
            }
            slot.stream      = stream;
            slot.in_host_use = false;
        }
        if(ev_err != hipSuccess)
            throw std::invalid_argument(
                "qr_tdm_page_tile launch contract: split workspace hipEventRecord failed");
    }

    private:
    void ReleaseNoThrow() noexcept
    {
        if(!active)
            return;
        active      = false;
        auto& mu    = GetFmhaBatchPrefillSplitWorkspaceMutex();
        auto& slots = GetFmhaBatchPrefillSplitWorkspaceSlots();
        std::lock_guard<std::mutex> lock(mu);
        auto& slot = slots[slot_index];
        if(IsFmhaBatchPrefillSplitWorkspaceMultiStreamDev(slot.dev))
        {
            if(slot.ready_ev == nullptr)
            {
                ScopedHipDeviceGuard dev_guard(slot.dev);
                (void)hipEventCreateWithFlags(&slot.ready_ev, hipEventDisableTiming);
            }
            if(slot.ready_ev != nullptr)
                slot.has_recorded_ev = (hipEventRecord(slot.ready_ev, stream) == hipSuccess);
        }
        else
        {
            slot.has_recorded_ev = false;
        }
        slot.stream      = stream;
        slot.in_host_use = false;
    }
};

CK_TILE_HOST FmhaBatchPrefillSplitWorkspaceLease
AcquireFmhaBatchPrefillSplitWorkspace(hipStream_t stream, std::size_t needed_bytes)
{
    const int dev = detail::resolve_device_id(stream);
    if(dev < 0)
        throw std::invalid_argument(
            "qr_tdm_page_tile launch contract: failed to resolve HIP device for split workspace");

    auto& mu    = GetFmhaBatchPrefillSplitWorkspaceMutex();
    auto& slots = GetFmhaBatchPrefillSplitWorkspaceSlots();
    std::lock_guard<std::mutex> lock(mu);
    ScopedHipDeviceGuard dev_guard(dev);

    auto ensure_event = [](FmhaBatchPrefillSplitWorkspaceSlot& slot) {
        if(slot.ready_ev == nullptr)
        {
            if(hipEventCreateWithFlags(&slot.ready_ev, hipEventDisableTiming) != hipSuccess ||
               slot.ready_ev == nullptr)
                throw std::invalid_argument(
                    "qr_tdm_page_tile launch contract: split workspace hipEventCreate failed");
        }
    };

    // 1. Exact (dev, stream) reuse when capacity suffices.
    // Same-stream launches are strictly FIFO-ordered by HIP, so no hipStreamWaitEvent is needed;
    // single-stream devices also skip hipEventRecord on Release() until a second stream appears.
    bool has_any_dev_slot    = false;
    std::size_t same_s_small = static_cast<std::size_t>(-1);
    for(std::size_t i = 0; i < slots.size(); ++i)
    {
        auto& slot = slots[i];
        if(slot.dev != dev)
            continue;
        has_any_dev_slot = true;
        if(!slot.in_host_use && slot.stream == stream && slot.ptr != nullptr)
        {
            if(slot.cap >= needed_bytes)
            {
                slot.in_host_use = true;
                return FmhaBatchPrefillSplitWorkspaceLease{i, stream, slot.ptr};
            }
            if(same_s_small == static_cast<std::size_t>(-1))
                same_s_small = i;
        }
    }

    const std::size_t alloc_bytes = max(needed_bytes, std::size_t{32} << 20);

    // 1b. Grow an existing same-stream slot in place (rare; only when workspace exceeds prior cap)
    // so single-stream workloads stay on a single slot without triggering multi-stream mode.
    if(same_s_small != static_cast<std::size_t>(-1))
    {
        auto& slot = slots[same_s_small];
        if(hipStreamSynchronize(stream) != hipSuccess)
            throw std::invalid_argument(
                "qr_tdm_page_tile launch contract: split workspace hipStreamSynchronize failed");
        const hipError_t free_err = hipFree(slot.ptr);
        slot.ptr                  = nullptr;
        slot.cap                  = 0;
        slot.has_recorded_ev      = false;
        if(free_err != hipSuccess)
            throw std::invalid_argument(
                "qr_tdm_page_tile launch contract: split workspace hipFree failed");
        float* p = nullptr;
        if(hipMalloc(&p, alloc_bytes) != hipSuccess || p == nullptr)
            throw std::invalid_argument(
                "qr_tdm_page_tile launch contract: split workspace hipMalloc failed");
        slot.ptr         = p;
        slot.cap         = alloc_bytes;
        slot.stream      = stream;
        slot.in_host_use = true;
        return FmhaBatchPrefillSplitWorkspaceLease{same_s_small, stream, slot.ptr};
    }

    if(has_any_dev_slot)
        MarkFmhaBatchPrefillSplitWorkspaceMultiStreamDev(dev);

    // 2. Completed slot on the same device from any finished stream with sufficient capacity.
    // Only slots with an explicitly recorded completion event may be reclaimed across streams.
    std::size_t resize_candidate = static_cast<std::size_t>(-1);
    for(std::size_t i = 0; i < slots.size(); ++i)
    {
        auto& slot = slots[i];
        if(slot.dev != dev || slot.in_host_use || !slot.has_recorded_ev || slot.ready_ev == nullptr)
            continue;
        const hipError_t q_err = hipEventQuery(slot.ready_ev);
        if(q_err == hipSuccess)
        {
            if(slot.cap >= needed_bytes && slot.ptr != nullptr)
            {
                slot.stream      = stream;
                slot.in_host_use = true;
                return FmhaBatchPrefillSplitWorkspaceLease{i, stream, slot.ptr};
            }
            if(resize_candidate == static_cast<std::size_t>(-1))
                resize_candidate = i;
        }
        else if(q_err != hipErrorNotReady)
        {
            throw std::invalid_argument(
                "qr_tdm_page_tile launch contract: split workspace hipEventQuery failed");
        }
    }

    // 3. Resize an already-idle slot on the same device (no cross-stream sync required).
    if(resize_candidate != static_cast<std::size_t>(-1))
    {
        auto& slot = slots[resize_candidate];
        ensure_event(slot);
        if(slot.ptr != nullptr)
        {
            const hipError_t free_err = hipFree(slot.ptr);
            slot.ptr                  = nullptr;
            slot.cap                  = 0;
            slot.has_recorded_ev      = false;
            if(free_err != hipSuccess)
                throw std::invalid_argument(
                    "qr_tdm_page_tile launch contract: split workspace hipFree failed");
        }
        float* p = nullptr;
        if(hipMalloc(&p, alloc_bytes) != hipSuccess || p == nullptr)
            throw std::invalid_argument(
                "qr_tdm_page_tile launch contract: split workspace hipMalloc failed");
        slot.ptr         = p;
        slot.cap         = alloc_bytes;
        slot.stream      = stream;
        slot.in_host_use = true;
        return FmhaBatchPrefillSplitWorkspaceLease{resize_candidate, stream, slot.ptr};
    }

    // 4. Allocate a dedicated slot so concurrent streams / threads never share HBM workspaces.
    FmhaBatchPrefillSplitWorkspaceSlot fresh{};
    fresh.dev = dev;
    if(IsFmhaBatchPrefillSplitWorkspaceMultiStreamDev(dev))
        ensure_event(fresh);
    float* p = nullptr;
    if(hipMalloc(&p, alloc_bytes) != hipSuccess || p == nullptr)
    {
        if(fresh.ready_ev != nullptr)
            (void)hipEventDestroy(fresh.ready_ev);
        throw std::invalid_argument(
            "qr_tdm_page_tile launch contract: split workspace hipMalloc failed");
    }
    fresh.ptr             = p;
    fresh.cap             = alloc_bytes;
    fresh.stream          = stream;
    fresh.in_host_use     = true;
    const std::size_t idx = slots.size();
    slots.push_back(fresh);
    return FmhaBatchPrefillSplitWorkspaceLease{idx, stream, p};
}

// Single-owner 2D GQA head-packing & M256-w8 grid-sizing helpers shared between
// FmhaBatchPrefillQrTdmPageTileKernel and generated fmha_batch_prefill_api.cpp host dispatch.
CK_TILE_HOST_DEVICE constexpr index_t ComputeFmhaPageTileCandPackShift(bool can_pack,
                                                                       index_t k_m0,
                                                                       index_t k_waves,
                                                                       index_t q_align,
                                                                       index_t num_head_q,
                                                                       index_t nhead_ratio_qk,
                                                                       index_t hdim_q,
                                                                       index_t hdim_v,
                                                                       index_t stride_q,
                                                                       index_t nhead_stride_q,
                                                                       index_t stride_o,
                                                                       index_t nhead_stride_o,
                                                                       index_t k_n0 = 128)
{
    if(!can_pack || k_m0 <= 0 || k_waves <= 0 || q_align <= 0)
        return 0;
    if(nhead_ratio_qk <= 1 || num_head_q <= 0 || num_head_q % nhead_ratio_qk != 0)
        return 0;
    if(hdim_q <= 0 || hdim_v <= 0 || nhead_stride_q < hdim_q || stride_q < hdim_q ||
       nhead_stride_q % q_align != 0 || stride_q % q_align != 0)
        return 0;
    if(nhead_stride_o < hdim_v || stride_o < hdim_v)
        return 0;
    if((k_m0 == 256 || k_m0 == 128) && k_n0 == 64 &&
       (nhead_stride_q != hdim_q || nhead_stride_o != hdim_v))
        return 0;
    const uint32_t max_pack_rows =
        (k_m0 == 256 || k_n0 == 64) ? 8u : static_cast<uint32_t>(k_m0 / max(k_waves, index_t{1}));
    const uint32_t ratio  = static_cast<uint32_t>(nhead_ratio_qk);
    const uint32_t lowbit = ratio & (~ratio + 1u);
    const uint32_t pack_g = lowbit < max_pack_rows ? lowbit : max_pack_rows;
    index_t shift         = 0;
    for(uint32_t v = pack_g; v > 1u; v >>= 1u)
        ++shift;
    return shift;
}

CK_TILE_HOST_DEVICE constexpr index_t ResolveFmhaPageTilePackShift(bool can_pack,
                                                                   bool is_masking,
                                                                   index_t window_size_left,
                                                                   index_t k_m0,
                                                                   index_t k_waves,
                                                                   index_t q_align,
                                                                   index_t q_rows,
                                                                   index_t num_head_q,
                                                                   index_t nhead_ratio_qk,
                                                                   index_t hdim_q,
                                                                   index_t hdim_v,
                                                                   index_t stride_q,
                                                                   index_t nhead_stride_q,
                                                                   index_t stride_o,
                                                                   index_t nhead_stride_o,
                                                                   index_t k_n0 = 128)
{
    const index_t cand_shift = ComputeFmhaPageTileCandPackShift(can_pack,
                                                                k_m0,
                                                                k_waves,
                                                                q_align,
                                                                num_head_q,
                                                                nhead_ratio_qk,
                                                                hdim_q,
                                                                hdim_v,
                                                                stride_q,
                                                                nhead_stride_q,
                                                                stride_o,
                                                                nhead_stride_o,
                                                                k_n0);
    if(cand_shift <= 0 || q_rows <= 0)
        return 0;
    const index_t unpacked_wgs = ck_tile::integer_divide_ceil(q_rows, k_m0) * num_head_q;
    const index_t packed_wgs =
        ck_tile::integer_divide_ceil(q_rows, k_m0 >> cand_shift) * (num_head_q >> cand_shift);
    const bool prefer_m256_pack =
        (k_m0 == 256) && (is_masking ? (window_size_left < 0 && packed_wgs == unpacked_wgs)
                                     : (packed_wgs == unpacked_wgs));
    const bool prefer_m256_n64_pack = (k_m0 == 256 && k_n0 == 64) && (packed_wgs <= unpacked_wgs);
    const bool prefer_n64_pack      = (k_m0 == 128 && k_n0 == 64) && (packed_wgs <= unpacked_wgs);
    return (packed_wgs < unpacked_wgs || prefer_m256_pack || prefer_m256_n64_pack ||
            prefer_n64_pack)
               ? cand_shift
               : 0;
}

CK_TILE_HOST constexpr unsigned ComputeFmhaPageTilePackedNumBlocks(bool can_pack,
                                                                   bool is_masking,
                                                                   index_t window_size_left,
                                                                   index_t batch,
                                                                   index_t max_seqlen_q,
                                                                   index_t num_head_q,
                                                                   index_t num_head_k,
                                                                   index_t hdim_q,
                                                                   index_t hdim_v,
                                                                   index_t q_align,
                                                                   index_t stride_q,
                                                                   index_t nhead_stride_q,
                                                                   index_t stride_o,
                                                                   index_t nhead_stride_o,
                                                                   index_t k_m0,
                                                                   index_t k_n0 = 128)
{
    if(batch <= 0 || max_seqlen_q <= 0 || num_head_q <= 0 || k_m0 <= 0)
        return 0u;
    const index_t ratio =
        (num_head_k > 0 && num_head_q % num_head_k == 0) ? (num_head_q / num_head_k) : 0;
    const index_t k_waves    = (k_m0 == 256 && k_n0 == 128) ? 8 : 4;
    const index_t pack_shift = ResolveFmhaPageTilePackShift(can_pack,
                                                            is_masking,
                                                            window_size_left,
                                                            k_m0,
                                                            k_waves,
                                                            q_align,
                                                            max_seqlen_q,
                                                            num_head_q,
                                                            ratio,
                                                            hdim_q,
                                                            hdim_v,
                                                            stride_q,
                                                            nhead_stride_q,
                                                            stride_o,
                                                            nhead_stride_o,
                                                            k_n0);
    const index_t eff_heads  = num_head_q >> pack_shift;
    const index_t eff_km0    = k_m0 >> pack_shift;
    const index_t num_m      = ck_tile::integer_divide_ceil(max_seqlen_q, eff_km0);
    return static_cast<unsigned>(batch) * static_cast<unsigned>(eff_heads) *
           static_cast<unsigned>(num_m);
}

CK_TILE_HOST constexpr bool CanUseFmhaPageTileM256W8(bool can_pack,
                                                     bool is_bottom_right_causal_mask,
                                                     index_t window_size_left,
                                                     index_t window_size_right,
                                                     unsigned num_cus,
                                                     index_t batch,
                                                     index_t max_seqlen_q,
                                                     index_t max_seqlen_k,
                                                     index_t num_head_q,
                                                     index_t num_head_k,
                                                     index_t hdim_q,
                                                     index_t hdim_v,
                                                     index_t stride_q,
                                                     index_t nhead_stride_q,
                                                     index_t stride_o,
                                                     index_t nhead_stride_o)
{
    if(!can_pack || !is_bottom_right_causal_mask || window_size_left >= 0 ||
       window_size_right != 0 || batch <= 0 || max_seqlen_q <= 0 || max_seqlen_k < 4096 ||
       num_head_k <= 0 || num_head_q <= num_head_k || (num_head_q % num_head_k) != 0 ||
       (num_head_q % 8) != 0)
        return false;
    const index_t ratio      = num_head_q / num_head_k;
    const index_t pack_shift = ResolveFmhaPageTilePackShift(true,
                                                            true,
                                                            window_size_left,
                                                            256,
                                                            8,
                                                            8,
                                                            max_seqlen_q,
                                                            num_head_q,
                                                            ratio,
                                                            hdim_q,
                                                            hdim_v,
                                                            stride_q,
                                                            nhead_stride_q,
                                                            stride_o,
                                                            nhead_stride_o);
    if(pack_shift != 3)
        return false;
    const unsigned wgps     = num_cus > 2u ? (num_cus / 2u) : 1u;
    const unsigned m256_wgs = ComputeFmhaPageTilePackedNumBlocks(true,
                                                                 true,
                                                                 window_size_left,
                                                                 batch,
                                                                 max_seqlen_q,
                                                                 num_head_q,
                                                                 num_head_k,
                                                                 hdim_q,
                                                                 hdim_v,
                                                                 8,
                                                                 stride_q,
                                                                 nhead_stride_q,
                                                                 stride_o,
                                                                 nhead_stride_o,
                                                                 256);
    const long_index_t prefix =
        static_cast<long_index_t>(max_seqlen_k) - static_cast<long_index_t>(max_seqlen_q);
    return (m256_wgs >= 16u && m256_wgs <= wgps && prefix >= 12288) ||
           (m256_wgs > wgps && m256_wgs < 2u * wgps && prefix >= 49152);
}

// Dispatch predicate for 8-wave D128 M256xN128 3-slot 1-barrier anti-phase paged prefill
// (ported from PR #17530 GFX125_D128_SCHED_M256_N128_CONSTRAINT).
CK_TILE_HOST constexpr bool CanUseFmhaPageTileD128M256W8(bool can_use_m256,
                                                         bool is_unmasked,
                                                         bool is_causal_or_left_window,
                                                         index_t window_size_left,
                                                         index_t window_size_right,
                                                         unsigned num_cus,
                                                         index_t batch,
                                                         index_t max_seqlen_q,
                                                         index_t max_seqlen_k,
                                                         index_t num_head_q)
{
    if(!can_use_m256 || num_cus == 0u || batch <= 0 || num_head_q <= 0 || max_seqlen_q < 256 ||
       max_seqlen_k <= 0)
        return false;
    const uint64_t q_tiles = static_cast<uint64_t>((max_seqlen_q + 255) / 256);
    const uint64_t m256_wgs =
        static_cast<uint64_t>(batch) * static_cast<uint64_t>(num_head_q) * q_tiles;
    const uint64_t cus64 = static_cast<uint64_t>(num_cus);
    if(m256_wgs < cus64)
        return false;
    if(is_unmasked)
        return max_seqlen_k >= 16384 || (max_seqlen_k >= 8192 && m256_wgs >= 2ULL * cus64);
    if(!is_causal_or_left_window || window_size_right != 0)
        return false;
    if(window_size_left < 0 || window_size_left >= 16384)
    {
        if(max_seqlen_q >= 32768 && max_seqlen_k >= 32768)
            return true;
        if(max_seqlen_q >= 16384 && max_seqlen_k >= 16384 && m256_wgs >= 20ULL * cus64)
            return true;
    }
    if(window_size_left < 0 && max_seqlen_q >= 2048 &&
       static_cast<int64_t>(max_seqlen_k) - static_cast<int64_t>(max_seqlen_q) >= 24576 &&
       m256_wgs > 2ULL * cus64)
    {
        return true;
    }
    return false;
}

// Dispatch predicate for 4-wave D64 M128xN64 + 16Qx8G GQA-packed short-KV causal specialist
// (Occ = 4, s_set_vgpr_msb = 0; cuts upper-triangle causal KV tiles by up to 25%).
CK_TILE_HOST constexpr bool CanUseFmhaPageTileD64M128N64(bool can_pack,
                                                         bool is_bottom_right_causal_mask,
                                                         index_t window_size_left,
                                                         index_t window_size_right,
                                                         unsigned num_cus,
                                                         index_t batch,
                                                         index_t max_seqlen_q,
                                                         index_t max_seqlen_k,
                                                         index_t num_head_q,
                                                         index_t num_head_k,
                                                         index_t hdim_q,
                                                         index_t hdim_v,
                                                         index_t stride_q,
                                                         index_t nhead_stride_q,
                                                         index_t stride_o,
                                                         index_t nhead_stride_o)
{
    if(!can_pack || !is_bottom_right_causal_mask || window_size_right != 0 || num_cus == 0u ||
       batch <= 0 || max_seqlen_q < 64 || max_seqlen_q > 512 || max_seqlen_k <= 0 ||
       max_seqlen_k > 512 || num_head_k <= 0 || num_head_q <= num_head_k ||
       (num_head_q % num_head_k) != 0 || (num_head_q % 8) != 0)
        return false;
    if(window_size_left >= 0 &&
       static_cast<int64_t>(window_size_left) + 1 < static_cast<int64_t>(max_seqlen_k))
        return false;
    if(static_cast<int64_t>(max_seqlen_k) - static_cast<int64_t>(max_seqlen_q) > 128)
        return false;
    const index_t ratio      = num_head_q / num_head_k;
    const index_t pack_shift = ResolveFmhaPageTilePackShift(true,
                                                            true,
                                                            -1,
                                                            128,
                                                            4,
                                                            8,
                                                            max_seqlen_q,
                                                            num_head_q,
                                                            ratio,
                                                            hdim_q,
                                                            hdim_v,
                                                            stride_q,
                                                            nhead_stride_q,
                                                            stride_o,
                                                            nhead_stride_o,
                                                            64);
    if(pack_shift != 3)
        return false;
    const uint64_t q_tiles = static_cast<uint64_t>((max_seqlen_q + 15) / 16);
    const uint64_t n64_wgs =
        static_cast<uint64_t>(batch) * static_cast<uint64_t>(num_head_q >> 3) * q_tiles;
    const uint64_t cus64     = static_cast<uint64_t>(num_cus);
    const uint64_t two_cus   = uint64_t{2} * cus64;
    const uint64_t three_cus = uint64_t{3} * cus64;
    const uint64_t min_wgs   = max_seqlen_q <= 128
                                   ? (two_cus > uint64_t{512} ? two_cus : uint64_t{512})
                                   : (three_cus > uint64_t{1024} ? three_cus : uint64_t{1024});
    return n64_wgs >= min_wgs;
}

// Dispatch predicate for 4-wave D64 BF16 M256xN64 Occ=2 inline-ASM mainloop (100% Exact Online
// Softmax via LazyMax-Exact + Unified Single-Tile Cold Exact Handler). Covers GQA-2/4/8
// contiguous-head vLLM P64 vectorized and linear KV caches (dense, causal, and large-grid SWA).
CK_TILE_HOST bool CanUseFmhaPageTileD64M256N64Asm(bool ok_base,
                                                  bool is_vec,
                                                  bool is_unmasked,
                                                  bool is_valid_mask,
                                                  index_t window_size_left,
                                                  unsigned num_cus,
                                                  index_t batch,
                                                  index_t max_seqlen_q,
                                                  index_t max_seqlen_k,
                                                  index_t num_head_q,
                                                  index_t num_head_k,
                                                  index_t hdim_q,
                                                  index_t hdim_v,
                                                  const void* q_ptr,
                                                  const void* k_ptr,
                                                  const void* v_ptr,
                                                  const void* o_ptr,
                                                  const void* o_acc_ptr,
                                                  index_t stride_q,
                                                  index_t nhead_stride_q,
                                                  index_t stride_k,
                                                  index_t nhead_stride_k,
                                                  index_t stride_v,
                                                  index_t nhead_stride_v,
                                                  index_t stride_o,
                                                  index_t nhead_stride_o,
                                                  index_t batch_stride_k,
                                                  index_t batch_stride_v)
{
    if(!ok_base || (!is_unmasked && !is_valid_mask) || num_cus == 0u || batch <= 0 ||
       max_seqlen_q <= 0 || max_seqlen_k < 2048 || hdim_q != 64 || hdim_v != 64 ||
       num_head_k <= 0 || num_head_q <= num_head_k || (num_head_q % num_head_k) != 0)
        return false;
    if((reinterpret_cast<uintptr_t>(q_ptr) & 15u) != 0u ||
       (reinterpret_cast<uintptr_t>(k_ptr) & 15u) != 0u ||
       (reinterpret_cast<uintptr_t>(v_ptr) & 15u) != 0u ||
       (reinterpret_cast<uintptr_t>(o_ptr) & 15u) != 0u ||
       (reinterpret_cast<uintptr_t>(o_acc_ptr) & 15u) != 0u)
        return false;
    if(stride_q < 64 || (stride_q % 8) != 0 || stride_o < 64 || (stride_o % 8) != 0 ||
       nhead_stride_q != 64 || nhead_stride_o != 64)
        return false;
    if(batch_stride_k < 64 * 64 || (batch_stride_k % 8) != 0 || batch_stride_v < 64 * 64 ||
       (batch_stride_v % 8) != 0)
        return false;
    if(num_head_k > 1 && ((nhead_stride_k % 8) != 0 || (nhead_stride_v % 8) != 0))
        return false;
    if(!is_vec)
    {
        constexpr index_t kMaxLinKvStride = 33554431; // 64 * stride < 2^31 for 32-bit sub-wave off
        if(stride_k < 64 || (stride_k % 8) != 0 || stride_k > kMaxLinKvStride || stride_v < 64 ||
           (stride_v % 8) != 0 || stride_v > kMaxLinKvStride)
            return false;
        if(static_cast<long_index_t>(batch_stride_k) < static_cast<long_index_t>(64) * stride_k ||
           static_cast<long_index_t>(batch_stride_v) < static_cast<long_index_t>(64) * stride_v)
            return false;
    }
    const int64_t prefix = static_cast<int64_t>(max_seqlen_k) - static_cast<int64_t>(max_seqlen_q);
    if(prefix <= 0 && max_seqlen_k <= 2048)
        return false;
    const index_t ratio      = num_head_q / num_head_k;
    const index_t eff_win_l  = is_unmasked ? index_t{-1} : window_size_left;
    const index_t pack_shift = ResolveFmhaPageTilePackShift(true,
                                                            !is_unmasked,
                                                            eff_win_l,
                                                            256,
                                                            4,
                                                            8,
                                                            max_seqlen_q,
                                                            num_head_q,
                                                            ratio,
                                                            64,
                                                            64,
                                                            stride_q,
                                                            nhead_stride_q,
                                                            stride_o,
                                                            nhead_stride_o,
                                                            64);
    if(pack_shift <= 0)
        return false;
    const unsigned m256_wgs = ComputeFmhaPageTilePackedNumBlocks(true,
                                                                 !is_unmasked,
                                                                 eff_win_l,
                                                                 batch,
                                                                 max_seqlen_q,
                                                                 num_head_q,
                                                                 num_head_k,
                                                                 64,
                                                                 64,
                                                                 8,
                                                                 stride_q,
                                                                 nhead_stride_q,
                                                                 stride_o,
                                                                 nhead_stride_o,
                                                                 256,
                                                                 64);
    if(m256_wgs < 16u)
        return false;
    if(prefix <= 0 && max_seqlen_k <= 4096 && (is_unmasked || window_size_left < 0) &&
       m256_wgs <= 3u * num_cus)
        return false;
    if(!is_unmasked && window_size_left >= 0 && m256_wgs < 2u * num_cus)
        return false;
    if((is_unmasked || window_size_left < 0) && max_seqlen_k <= 8192 && m256_wgs <= 2u * num_cus)
        return false;
    return true;
}

// Dispatch predicate for 4-wave D64 BF16 M128xN64 Occ=4 inline-ASM mainloop (Bank-0 <=256 VGPR,
// 0 s_set_vgpr_msb, 100% Exact Online Softmax via LazyMax-Exact + Unified Single-Tile Cold Exact
// Handler, coalesced wave-private XOR-swizzled LDS -> global_store_b128 epilogue). Covers all
// GQA-2/4/8 contiguous-head vLLM P64 vectorized and linear KV shapes not routed to M256xN64 ASM.
CK_TILE_HOST bool CanUseFmhaPageTileD64M128N64Asm(bool ok_base,
                                                  bool is_vec,
                                                  bool is_unmasked,
                                                  bool is_valid_mask,
                                                  index_t window_size_left,
                                                  unsigned num_cus,
                                                  index_t batch,
                                                  index_t max_seqlen_q,
                                                  index_t max_seqlen_k,
                                                  index_t num_head_q,
                                                  index_t num_head_k,
                                                  index_t hdim_q,
                                                  index_t hdim_v,
                                                  const void* q_ptr,
                                                  const void* k_ptr,
                                                  const void* v_ptr,
                                                  const void* o_ptr,
                                                  const void* o_acc_ptr,
                                                  index_t stride_q,
                                                  index_t nhead_stride_q,
                                                  index_t stride_k,
                                                  index_t nhead_stride_k,
                                                  index_t stride_v,
                                                  index_t nhead_stride_v,
                                                  index_t stride_o,
                                                  index_t nhead_stride_o,
                                                  index_t batch_stride_k,
                                                  index_t batch_stride_v)
{
    if(!ok_base || (!is_unmasked && !is_valid_mask) || num_cus == 0u || batch <= 0 ||
       max_seqlen_q <= 0 || max_seqlen_k <= 0 || hdim_q != 64 || hdim_v != 64 || num_head_k <= 0 ||
       num_head_q <= num_head_k || (num_head_q % num_head_k) != 0)
        return false;
    if((reinterpret_cast<uintptr_t>(q_ptr) & 15u) != 0u ||
       (reinterpret_cast<uintptr_t>(k_ptr) & 15u) != 0u ||
       (reinterpret_cast<uintptr_t>(v_ptr) & 15u) != 0u ||
       (reinterpret_cast<uintptr_t>(o_ptr) & 15u) != 0u ||
       (reinterpret_cast<uintptr_t>(o_acc_ptr) & 15u) != 0u)
        return false;
    constexpr index_t kMaxOByteStrideElems = 8388607; // 128 * stride * 4 < 2^32 for 32-bit O off
    if(stride_q < 64 || (stride_q % 8) != 0 || stride_o < 64 || (stride_o % 8) != 0 ||
       stride_o > kMaxOByteStrideElems || nhead_stride_q != 64 || nhead_stride_o != 64)
        return false;
    if(batch_stride_k < 64 * 64 || (batch_stride_k % 8) != 0 || batch_stride_v < 64 * 64 ||
       (batch_stride_v % 8) != 0)
        return false;
    if(num_head_k > 1 && ((nhead_stride_k % 8) != 0 || (nhead_stride_v % 8) != 0))
        return false;
    if(!is_vec)
    {
        constexpr index_t kMaxLinKvStride = 33554431; // 64 * stride < 2^31 for 32-bit sub-wave off
        if(stride_k < 64 || (stride_k % 8) != 0 || stride_k > kMaxLinKvStride || stride_v < 64 ||
           (stride_v % 8) != 0 || stride_v > kMaxLinKvStride)
            return false;
        if(static_cast<long_index_t>(batch_stride_k) < static_cast<long_index_t>(64) * stride_k ||
           static_cast<long_index_t>(batch_stride_v) < static_cast<long_index_t>(64) * stride_v)
            return false;
    }
    const index_t ratio      = num_head_q / num_head_k;
    const index_t eff_win_l  = is_unmasked ? index_t{-1} : window_size_left;
    const index_t pack_shift = ResolveFmhaPageTilePackShift(true,
                                                            !is_unmasked,
                                                            eff_win_l,
                                                            128,
                                                            4,
                                                            8,
                                                            max_seqlen_q,
                                                            num_head_q,
                                                            ratio,
                                                            64,
                                                            64,
                                                            stride_q,
                                                            nhead_stride_q,
                                                            stride_o,
                                                            nhead_stride_o,
                                                            64);
    return pack_shift > 0;
}

} // namespace detail

// Batch prefill over a paged KV cache with a physical page size independent of the logical N128
// KV tile (M128 or M64 query tiles); reads page IDs from a vLLM 2D block table or an SGLang 1D
// page list.
//
// gfx1250 only: BF16 or FP16, group mode, linear [page, token, kv_head, dim] or vectorized
// (K [page, kv_head, dim / 8, token, 8], V [page, kv_head, token / 8, dim, 8]) K/V pools,
// D64/V64 or D128/V128, no mask or a left/right window aligned to the top-left or
// bottom-right corner (causal is left unbounded, right 0; a bounded left is a sliding window),
// optional sink tokens (sink_size) and per-head sink logits (sink_ptr), optional tanh logits soft
// cap (no bias), optional elementwise bias or ALiBi, optional LSE output, no dropout.
// FP8 (fp8bf16, BlockFmhaBatchPrefillPipelineQRKSVSTdmSchedFp8PageTile): FP8 Q and linear
// [page, token, kv_head, dim] or vectorized (16-element vectors: K [page, kv_head, dim / 16,
// token, 16], V [page, kv_head, token / 16, dim, 16]) FP8 K/V pools, BF16 O, per-tensor descales
// (q/k/v_descale_ptr, one fp32 each: the
// kernel reads one element and cannot check the count), D64/V64, P64, vLLM block table, M128 or
// M64, no mask or a window as above, no sink tokens or logits, bias, soft cap or LSE. Codegen,
// host dispatch and device compilation admit gfx1250 only (excluding unvalidated gfx1251 and
// gfx1250-strict targets). Build with
// the scheduled-TDM FMHA flags (-mllvm -amdgpu-expert-scheduling-mode
// -fgpu-flush-denormals-to-zero) and -DCK_TILE_FMHA_PAGE_TILE_EXPERT_SCHEDULING=1, which states the
// first flag to the pipelines (they do not compile without it), and one page-tile instance per
// translation unit, as generated: the generated code depends on what shares the unit, and the
// measured code is that of such units (a query-tail unit also holds its M128 main kernel, with the
// same code as in its own unit).
namespace detail {

template <typename Policy, typename Problem, typename = void>
struct fmha_page_tile_use_m256_three_slot : std::false_type
{
};

template <typename Policy, typename Problem>
struct fmha_page_tile_use_m256_three_slot<
    Policy,
    Problem,
    std::void_t<decltype(Policy::template UseM256ThreeSlot<Problem>())>>
    : std::integral_constant<bool, Policy::template UseM256ThreeSlot<Problem>()>
{
};

template <typename Pipeline, typename = void>
struct fmha_page_tile_use_asm_d64_m256n64 : std::false_type
{
};

template <typename Pipeline>
struct fmha_page_tile_use_asm_d64_m256n64<Pipeline,
                                          std::void_t<decltype(Pipeline::kUseAsmD64M256N64)>>
    : std::integral_constant<bool, Pipeline::kUseAsmD64M256N64>
{
};

template <typename Pipeline, typename = void>
struct fmha_page_tile_use_asm_d64_m128n64 : std::false_type
{
};

template <typename Pipeline>
struct fmha_page_tile_use_asm_d64_m128n64<Pipeline,
                                          std::void_t<decltype(Pipeline::kUseAsmD64M128N64)>>
    : std::integral_constant<bool, Pipeline::kUseAsmD64M128N64>
{
};

template <typename Kargs, typename = void>
struct fmha_page_tile_has_sink_size : std::false_type
{
};

template <typename Kargs>
struct fmha_page_tile_has_sink_size<Kargs,
                                    std::void_t<decltype(std::declval<const Kargs&>().sink_size)>>
    : std::true_type
{
};

template <typename Pipeline, typename = void>
struct fmha_page_tile_has_make_lse_block_tile : std::false_type
{
};

template <typename Pipeline>
struct fmha_page_tile_has_make_lse_block_tile<
    Pipeline,
    std::void_t<decltype(Pipeline::MakeLSEBlockTile())>> : std::true_type
{
};

} // namespace detail

template <typename FmhaPipeline_,
          typename EpiloguePipeline_,
          index_t KvSplits_      = 1,
          index_t QueryTailRows_ = 0,
          bool HasQTileOffset_   = false,
          bool SplitPartial_        = false,
          bool QPrescaled_          = false,
          bool GuardedMax_          = false>
struct FmhaBatchPrefillQrTdmPageTileKernel
    : private FmhaBatchPrefillWithPagedKVCacheKernel<FmhaPipeline_, EpiloguePipeline_>
{
    using Base         = FmhaBatchPrefillWithPagedKVCacheKernel<FmhaPipeline_, EpiloguePipeline_>;
    using FmhaPipeline = remove_cvref_t<FmhaPipeline_>;
    using EpiloguePipeline = remove_cvref_t<EpiloguePipeline_>;
    // KV split: the kernel arguments and the split strides of the caller's workspace.
    struct SplitKargs : Base::Kargs
    {
        index_t split_stride_o   = 0;
        index_t split_stride_lse = 0;
    };
    struct OffsetKargs : Base::Kargs
    {
        index_t q_tile_offset = 0;
    };
    struct RuntimeSplitKargs : Base::Kargs
    {
        float* partial_o_ptr          = nullptr;
        float* partial_lse_ptr        = nullptr;
        index_t num_splits            = 1;
        index_t ws_seq_stride         = 0;
        index_t q_row_limit           = 0;
        index_t stride_o_acc          = 0;
        index_t nhead_stride_o_acc    = 0;
        long_index_t split_stride_o   = 0;
        long_index_t nhead_stride_lse = 0;
        long_index_t split_stride_lse = 0;
    };
    using Kargs = std::conditional_t<
        KvSplits_ == 2,
        SplitKargs,
        std::conditional_t<SplitPartial_,
                           RuntimeSplitKargs,
                           std::conditional_t<HasQTileOffset_, OffsetKargs, typename Base::Kargs>>>;
    using PageBlockTableKargs = typename Base::PageBlockTableKargs;
    using QDataType           = typename FmhaPipeline::QDataType;
    using KDataType           = typename FmhaPipeline::KDataType;
    using VDataType           = typename FmhaPipeline::VDataType;
    using ODataType           = typename FmhaPipeline::ODataType;
    using SaccDataType        = typename FmhaPipeline::SaccDataType;
    using LSEDataType         = typename FmhaPipeline::LSEDataType;
    using BiasDataType        = remove_cvref_t<typename FmhaPipeline::BiasDataType>;
    using FmhaMask            = typename FmhaPipeline::FmhaMask;
    using Policy              = typename FmhaPipeline::Policy;

    using Base::BlockSize;

    using DefaultRawOStoreEpilogue =
        Default2DEpilogue<Default2DEpilogueProblem<typename FmhaPipeline::OaccDataType,
                                                   ODataType,
                                                   FmhaPipeline::kPadSeqLenQ,
                                                   FmhaPipeline::kPadHeadDimV>>;

    static constexpr bool kIsM256ThreeSlot =
        detail::fmha_page_tile_use_m256_three_slot<Policy, typename FmhaPipeline::Problem>::value;
    static constexpr bool kUseAsmD64M256N64 =
        detail::fmha_page_tile_use_asm_d64_m256n64<FmhaPipeline>::value;
    static constexpr bool kUseAsmD64M128N64 =
        detail::fmha_page_tile_use_asm_d64_m128n64<FmhaPipeline>::value;
    static constexpr bool kUseAsmD64N64 = kUseAsmD64M256N64 || kUseAsmD64M128N64;
    static constexpr bool kQPrescaled          = QPrescaled_;
    static constexpr bool kGuardedMax          = GuardedMax_;
    static constexpr bool kStrictOnlineSoftmax = !QPrescaled_ && !GuardedMax_;
    static_assert(!(QPrescaled_ && GuardedMax_));
    using QPrescaledKernel = FmhaBatchPrefillQrTdmPageTileKernel<FmhaPipeline_,
                                                                 EpiloguePipeline_,
                                                                 KvSplits_,
                                                                 QueryTailRows_,
                                                                 HasQTileOffset_,
                                                                 SplitPartial_,
                                                                 kUseAsmD64M256N64,
                                                                 false>;
    using GuardedMaxKernel = FmhaBatchPrefillQrTdmPageTileKernel<FmhaPipeline_,
                                                                 EpiloguePipeline_,
                                                                 KvSplits_,
                                                                 QueryTailRows_,
                                                                 HasQTileOffset_,
                                                                 SplitPartial_,
                                                                 false,
                                                                 kUseAsmD64M256N64>;

    // 2D GQA head packing folds pack_g = 2^pack_shift query heads belonging to the same KV head
    // into the M0 tile axis on ordinary unsplit launches without sink/bias/LSE.
    static constexpr bool kCanPackGqaHeads =
        KvSplits_ == 1 && QueryTailRows_ == 0 && !kIsM256ThreeSlot && !FmhaPipeline::kHasSink &&
        FmhaPipeline::BiasEnum == BlockAttentionBiasEnum::NO_BIAS && !Base::kStoreLSE &&
        std::is_same_v<EpiloguePipeline, DefaultRawOStoreEpilogue>;

    CK_TILE_HOST_DEVICE static constexpr index_t ComputeGqaPackShift(const Kargs& kargs)
    {
        return detail::ComputeFmhaPageTileCandPackShift(kCanPackGqaHeads,
                                                        FmhaPipeline::kM0,
                                                        FmhaPipeline::Geometry::kWaves,
                                                        FmhaPipeline::kAlignmentQ,
                                                        kargs.num_head_q,
                                                        kargs.nhead_ratio_qk,
                                                        kargs.hdim_q,
                                                        kargs.hdim_v,
                                                        kargs.stride_q,
                                                        kargs.nhead_stride_q,
                                                        kargs.stride_o,
                                                        kargs.nhead_stride_o,
                                                        FmhaPipeline::kN0);
    }

    static constexpr uint32_t kLaunchTagMagic              = 0x50540000u;
    static constexpr uint32_t kLaunchTagCluster4           = 0x00008000u;
    static constexpr uint32_t kLaunchTagGridModeMask       = 0x7Fu;
    static constexpr uint32_t kLaunchTagInvalid            = 0x5055FF00u;
    static constexpr uint16_t kCluster4WgMask              = 0x000Fu;
    static constexpr int64_t kKvIsolationThresholdBytes    = int64_t{16} << 20;
    static constexpr index_t kGridModeDefault              = 0;
    static constexpr index_t kGridModeKvSliceLpt           = 1;
    static constexpr index_t kGridModeGroupWgpL2           = 2;
    static constexpr index_t kGridModeM256Stream           = 5;
    static constexpr index_t kGridModeM256Stream256Cu      = 6;
    static constexpr index_t kGridModeKvSliceLptSnake256Cu = 7;

    static constexpr bool kSupportsGroupWgpL2 =
        FmhaMask::IsMasking && KvSplits_ == 1 && QueryTailRows_ == 0 && !HasQTileOffset_ &&
        !SplitPartial_ && (Base::QScaleEnum == BlockAttentionQuantScaleEnum::NO_SCALE) &&
        (FmhaPipeline::GetSmemSize() <= FmhaFwdGroupWgpL2Config::kMaxSmemTwoWgsPerCu) &&
        (EpiloguePipeline::GetSmemSize() <= FmhaFwdGroupWgpL2Config::kMaxSmemTwoWgsPerCu) &&
        (FmhaPipeline::kM0 != 256) && !(FmhaPipeline::kQKHeaddim == 64 && FmhaPipeline::kN0 == 64);
    static constexpr bool kSupportsM256StreamOrder =
        kIsM256ThreeSlot && KvSplits_ == 1 && QueryTailRows_ == 0 && !HasQTileOffset_ &&
        !SplitPartial_ && (Base::QScaleEnum == BlockAttentionQuantScaleEnum::NO_SCALE);
    static constexpr FmhaFwdGroupWgpL2MultiWaveKind kGroupWgpL2MultiWave =
        GetFmhaFwdGroupWgpL2MultiWaveKind<FmhaPipeline::kQKHeaddim,
                                          FmhaPipeline::kM0,
                                          FmhaPipeline::kN0>();

    CK_TILE_HOST static constexpr dim3
    GridSize(index_t batch, index_t heads, index_t queries, index_t dim)
    {
        const index_t q_rows = QueryTailRows_ > 0 ? QueryTailRows_ : queries;
        if(batch < 0 || heads < 0 || q_rows < 0 || dim < 0)
            return dim3(0x80000000u, 1u, 1u);
        return Base::GridSize(batch * KvSplits_, heads, q_rows, dim);
    }

    // Unpacked 4D grid helper that clears any launch tag previously written into kargs.seqlen_q.
    CK_TILE_HOST static constexpr dim3
    GridSize(index_t batch, index_t heads, index_t queries, index_t dim, Kargs& kargs)
    {
        const index_t q_rows = QueryTailRows_ > 0 ? QueryTailRows_ : queries;
        if(batch < 0 || heads < 0 || q_rows < 0 || dim < 0)
        {
            kargs.seqlen_q = static_cast<index_t>(kLaunchTagInvalid);
            return dim3(0x80000000u, 1u, 1u);
        }
        kargs.seqlen_q = -1;
        return GridSize(batch, heads, queries, dim);
    }

    // Adaptive GroupMode grid & GQA head packing:
    //  1. 2D GQA head packing (pack_shift > 0) activates whenever folding GQA heads into M0
    //     strictly reduces the total workgroup count (short or unaligned query lengths), cutting
    //     redundant KV cache passes by up to 8x while adding zero overhead on full M0-aligned Q.
    //  2. On 256-CU / 8-XCC gfx1250 (strictly topology-gated via GetFmhaFwdCuXccTopology(stream)):
    //     - grid_mode == 2 (GroupWgpL2): pairs (T-1-p, p) causal tiles on co-resident WGs and pins
    //       GQA streams to the two 4-XCC L2 domains (LUT 0x32176540u) on dim3(eff_heads, num_m,
    //       batch).
    //  3. Otherwise selects KV-slice-isolated LPT (grid_mode == 1) for multi-slice >= 16 MiB
    //     non-steep-causal workloads, falling back to Global LPT (grid_mode == 0).
    CK_TILE_HOST static dim3 GridSize(index_t batch,
                                      index_t heads,
                                      index_t queries,
                                      index_t dim,
                                      index_t max_seqlen_k,
                                      Kargs& kargs,
                                      hipStream_t stream = nullptr)
    {
        const index_t q_rows = QueryTailRows_ > 0 ? QueryTailRows_ : queries;
        if(batch < 0 || heads < 0 || q_rows < 0 || dim < 0)
        {
            kargs.seqlen_q = static_cast<index_t>(kLaunchTagInvalid);
            return dim3(0x80000000u, 1u, 1u);
        }
        const index_t win_left = [&]() {
            if constexpr(FmhaMask::IsMasking)
                return kargs.window_size_left;
            else
                return index_t{-1};
        }();
        index_t pack_shift = detail::ResolveFmhaPageTilePackShift(kCanPackGqaHeads,
                                                                  FmhaMask::IsMasking,
                                                                  win_left,
                                                                  FmhaPipeline::kM0,
                                                                  FmhaPipeline::Geometry::kWaves,
                                                                  FmhaPipeline::kAlignmentQ,
                                                                  q_rows,
                                                                  heads,
                                                                  kargs.nhead_ratio_qk,
                                                                  kargs.hdim_q,
                                                                  kargs.hdim_v,
                                                                  kargs.stride_q,
                                                                  kargs.nhead_stride_q,
                                                                  kargs.stride_o,
                                                                  kargs.nhead_stride_o,
                                                                  FmhaPipeline::kN0);
        if constexpr(kUseAsmD64M128N64)
        {
            // Prefer 32Qx4G (pack_shift=2) over 16Qx8G (pack_shift=3) when q_rows >= 128 and
            // divisible by 32: identical total WG count with 2x longer Q tiles per WG and 2x more
            // head groups per KV head.
            if(pack_shift == 3 && q_rows >= 128 && (q_rows % 32) == 0)
                pack_shift = 2;
        }
        if constexpr(kUseAsmD64M256N64)
        {
            // Hardware 4-WG Cluster TDM Multicast (clusterDim = (4,1,1), wg_mask = 0x000F):
            // on GQA=8 long-KV non-SWA shapes with q_rows divisible by 128, switching from
            // 32Qx8G (pack_shift=3) to 128Qx2G (pack_shift=1) yields sub_per_kv=4 workgroups
            // per (batch, kv_head, q_tile) with identical K/V tiles, cutting GL2C reads ~4x.
            const bool is_swa_hc = [&]() {
                if constexpr(FmhaMask::IsMasking)
                    return kargs.window_size_left >= 0;
                else
                    return false;
            }();
            if(!is_swa_hc && max_seqlen_k >= 16384 && kargs.nhead_ratio_qk == 8 && q_rows >= 128 &&
               (q_rows % 128) == 0 && pack_shift == 3)
            {
                pack_shift = 1;
            }
        }

        const index_t num_m = ck_tile::integer_divide_ceil(q_rows, FmhaPipeline::kM0 >> pack_shift);
        const index_t num_n = ck_tile::integer_divide_ceil(dim, FmhaPipeline::kN1);
        const index_t eff_heads  = heads >> pack_shift;
        const index_t ratio      = max(kargs.nhead_ratio_qk, index_t{1});
        const index_t nhead_k    = heads / ratio;
        const index_t sub_per_kv = max(ratio >> pack_shift, index_t{1});
        const bool is_swa        = [&]() {
            if constexpr(FmhaMask::IsMasking)
                return kargs.window_size_left >= 0;
            else
                return false;
        }();
        const bool steep_causal = [&]() {
            if constexpr(FmhaMask::IsMasking)
                return max_seqlen_k <= 2 * q_rows;
            else
                return false;
        }();
        const bool unrestricted_causal = [&]() {
            if constexpr(FmhaMask::IsMasking)
                return kargs.window_size_left < 0 && kargs.window_size_right == 0 &&
                       kargs.mask_type != GenericAttentionMaskEnum::NO_MASK &&
                       kargs.mask_type != GenericAttentionMaskEnum::MASK_GENERIC;
            else
                return false;
        }();
        const auto [topo_cus, topo_xccs] = GetFmhaFwdCuXccTopology(stream);
        const bool is_256cu_8xcc =
            FmhaFwdGroupWgpL2Config::IsTarget256Cu8XccTopology(topo_cus, topo_xccs);

        index_t grid_mode = kGridModeDefault;
        if constexpr(kSupportsM256StreamOrder)
        {
            if(pack_shift == 0 && batch > 0 && heads > 0 && num_m > 0 && num_n == 1)
            {
                FmhaFwdWorkgroupFeatures features{};
                features.enable_256cu_wgp_l2 = is_256cu_8xcc;
                if constexpr(FmhaMask::IsMasking)
                {
                    features.causal_or_left_window =
                        kargs.window_size_right == 0 &&
                        kargs.mask_type != GenericAttentionMaskEnum::NO_MASK &&
                        kargs.mask_type != GenericAttentionMaskEnum::MASK_GENERIC;
                }
                const FmhaFwdWorkgroupGrid stream_grid{heads, num_m, batch, num_n, false};
                if(CanMapFmhaFwdM256StreamOrder<FmhaMask::IsMasking>(features, stream_grid, ratio))
                    grid_mode = is_256cu_8xcc ? kGridModeM256Stream256Cu : kGridModeM256Stream;
            }
        }
        if constexpr(kSupportsGroupWgpL2)
        {
            if(is_256cu_8xcc && pack_shift == 0 && unrestricted_causal && batch > 0 && heads > 0 &&
               num_n == 1)
            {
                FmhaFwdWorkgroupFeatures features{};
                features.enable_256cu_wgp_l2 = true;
                features.unrestricted_causal = true;
                const FmhaFwdWorkgroupGrid wgp_grid{heads, num_m, batch, num_n, false};
                if(CanMapFmhaFwdGroupWgpL2<kGroupWgpL2MultiWave>(features, wgp_grid, ratio))
                    grid_mode = kGridModeGroupWgpL2;
            }
        }
        if(grid_mode == kGridModeDefault)
        {
            const int64_t kv_slices      = static_cast<int64_t>(batch) * nhead_k;
            const int64_t total_kv_bytes = kv_slices *
                                           static_cast<int64_t>(max(max_seqlen_k, index_t{0})) *
                                           static_cast<int64_t>(kargs.hdim_q + kargs.hdim_v) *
                                           static_cast<int64_t>(sizeof(KDataType));
            const bool p0_swa_nolm =
                kStrictOnlineSoftmax && is_swa && (max_seqlen_k <= q_rows);
            if(KvSplits_ == 1 && QueryTailRows_ == 0 && !steep_causal && !p0_swa_nolm &&
               kv_slices > 1 && nhead_k > 0 && eff_heads == nhead_k * sub_per_kv &&
               (kUseAsmD64M256N64 || (!is_swa && total_kv_bytes >= kKvIsolationThresholdBytes)))
            {
                grid_mode = (kUseAsmD64M256N64 && is_256cu_8xcc && FmhaMask::IsMasking)
                                ? kGridModeKvSliceLptSnake256Cu
                                : kGridModeKvSliceLpt;
            }
        }

        const dim3 out_grids =
            (grid_mode == kGridModeKvSliceLpt || grid_mode == kGridModeKvSliceLptSnake256Cu)
                ? dim3(sub_per_kv * num_m * num_n, nhead_k, batch * KvSplits_)
                : ((grid_mode == kGridModeGroupWgpL2 || grid_mode == kGridModeM256Stream ||
                    grid_mode == kGridModeM256Stream256Cu)
                       ? dim3(eff_heads, num_m, batch)
                       : dim3(eff_heads, batch * KvSplits_, num_m * num_n));
        const bool hc_grid_ok = (grid_mode == kGridModeDefault ||
                                 grid_mode == kGridModeKvSliceLpt ||
                                 grid_mode == kGridModeKvSliceLptSnake256Cu);
        const uint32_t hc_bit =
            (kUseAsmD64M256N64 && hc_grid_ok && pack_shift == 1 && sub_per_kv == 4 &&
             (out_grids.x % 4u) == 0u)
                ? kLaunchTagCluster4
                : 0u;
        kargs.seqlen_q =
            static_cast<index_t>(kLaunchTagMagic | hc_bit | (static_cast<uint32_t>(grid_mode) << 8u) |
                                 static_cast<uint32_t>(pack_shift));
        return out_grids;
    }

    CK_TILE_DEVICE static constexpr auto
    GetPageTileIndex(const Kargs& kargs, index_t grid_mode, index_t pack_shift)
    {
        const index_t num_tile_n1 = ck_tile::integer_divide_ceil(kargs.hdim_v, FmhaPipeline::kN1);
        if constexpr(kSupportsM256StreamOrder)
        {
            if(grid_mode == kGridModeM256Stream || grid_mode == kGridModeM256Stream256Cu)
            {
                FmhaFwdWorkgroupFeatures features{};
                features.enable_256cu_wgp_l2   = (grid_mode == kGridModeM256Stream256Cu);
                features.causal_or_left_window = FmhaMask::IsMasking;
                const FmhaFwdWorkgroupGrid grid{static_cast<index_t>(gridDim.x),
                                                static_cast<index_t>(gridDim.y),
                                                static_cast<index_t>(gridDim.z),
                                                1,
                                                false};
                const FmhaFwdWorkgroup block{static_cast<index_t>(blockIdx.x),
                                             static_cast<index_t>(blockIdx.y),
                                             static_cast<index_t>(blockIdx.z)};
                const auto mapped = FmhaFwdBroadcastTileIndex(
                    MapFmhaFwdM256StreamWorkgroup<FmhaMask::IsMasking, true>(
                        features, grid, block, kargs.nhead_ratio_qk));
                return ck_tile::make_tuple(mapped.q_tile, mapped.v_tile, mapped.head, mapped.batch);
            }
        }
        if constexpr(kSupportsGroupWgpL2)
        {
            if(grid_mode == kGridModeGroupWgpL2)
            {
                const FmhaFwdWorkgroupGrid grid{static_cast<index_t>(gridDim.x),
                                                static_cast<index_t>(gridDim.y),
                                                static_cast<index_t>(gridDim.z),
                                                1,
                                                false};
                const FmhaFwdWorkgroup block{static_cast<index_t>(blockIdx.x),
                                             static_cast<index_t>(blockIdx.y),
                                             static_cast<index_t>(blockIdx.z)};
                const auto mapped = FmhaFwdBroadcastTileIndex(
                    MapFmhaFwdGroupWgpL2Workgroup(grid, block, kargs.nhead_ratio_qk));
                return ck_tile::make_tuple(mapped.q_tile, mapped.v_tile, mapped.head, mapped.batch);
            }
        }
        if(grid_mode == kGridModeKvSliceLpt || grid_mode == kGridModeKvSliceLptSnake256Cu)
        {
            const index_t sub_per_kv = max(kargs.nhead_ratio_qk >> pack_shift, index_t{1});
            index_t flat_x           = blockIdx.x;
            if constexpr(kUseAsmD64M256N64 && FmhaMask::IsMasking)
            {
                if(grid_mode == kGridModeKvSliceLptSnake256Cu && ((flat_x & 8) != 0) &&
                   ((flat_x | 7) < static_cast<index_t>(gridDim.x)))
                    flat_x ^= 7;
            }
            const index_t i_block    = sub_per_kv == 1 ? flat_x : (flat_x / sub_per_kv);
            const index_t i_sub      = sub_per_kv == 1 ? 0 : (flat_x - i_block * sub_per_kv);
            const index_t i_head_grp = blockIdx.y * sub_per_kv + i_sub;
            const index_t i_batch_sp = blockIdx.z;
            const index_t i_tile_m0  = num_tile_n1 == 1 ? i_block : (i_block / num_tile_n1);
            const index_t i_tile_n   = num_tile_n1 == 1 ? 0 : (i_block - i_tile_m0 * num_tile_n1);
            if constexpr(FmhaMask::IsMasking)
            {
                const index_t num_tile_m =
                    static_cast<index_t>(gridDim.x) / (sub_per_kv * num_tile_n1);
                return ck_tile::make_tuple(
                    num_tile_m - 1 - i_tile_m0, i_tile_n, i_head_grp, i_batch_sp);
            }
            return ck_tile::make_tuple(i_tile_m0, i_tile_n, i_head_grp, i_batch_sp);
        }
        const index_t i_block    = blockIdx.z;
        const index_t i_head_grp = blockIdx.x;
        const index_t i_batch_sp = blockIdx.y;
        const index_t i_tile_m0  = num_tile_n1 == 1 ? i_block : (i_block / num_tile_n1);
        const index_t i_tile_n   = num_tile_n1 == 1 ? 0 : (i_block - i_tile_m0 * num_tile_n1);
        if constexpr(FmhaMask::IsMasking)
        {
            const index_t num_tile_m = static_cast<index_t>(gridDim.z) / num_tile_n1;
            return ck_tile::make_tuple(
                num_tile_m - 1 - i_tile_m0, i_tile_n, i_head_grp, i_batch_sp);
        }
        return ck_tile::make_tuple(i_tile_m0, i_tile_n, i_head_grp, i_batch_sp);
    }
    static constexpr index_t kKvSplits      = KvSplits_;
    static constexpr index_t kQueryTailRows = QueryTailRows_;
    static_assert(KvSplits_ == 1 || KvSplits_ == 2);
    static_assert(QueryTailRows_ == 0 ||
                  (KvSplits_ == 2 && QueryTailRows_ % FmhaPipeline_::kM0 == 0));
    static_assert(KvSplits_ == 1 ||
                  ((FmhaPipeline::kPageBlockSize == 64 || FmhaPipeline::kPageBlockSize == 128) &&
                   (FmhaPipeline::kQKHeaddim == 64 || FmhaPipeline::kQKHeaddim == 128) &&
                   FmhaPipeline::kN0 == 128 && FmhaPipeline::kStoreLSE &&
                   FmhaPipeline::BiasEnum == BlockAttentionBiasEnum::NO_BIAS &&
                   !FmhaPipeline::kHasSink && !FmhaPipeline::kHasLogitsSoftCap &&
                   std::is_same_v<typename FmhaPipeline::ODataType, float>));
    // The page-tile policy takes an FP32 output for a KV-split partial
    // (detail::fmha_tdm_is_split_partial_v), so only a KV split has one.
    static_assert(KvSplits_ == 2 || !std::is_same_v<typename FmhaPipeline::ODataType, float>,
                  "an FP32 output is the partial output of a KV split");
    using Base::MakeKargs;

    // Kernel arguments of a KV split: MakeKargs's, with O and the LSE in the workspace, and the
    // workspace's split strides.
    CK_TILE_HOST static constexpr SplitKargs MakeSplitKargs(const typename Base::Kargs& kargs,
                                                            index_t split_stride_o,
                                                            index_t split_stride_lse)
    {
        return SplitKargs{kargs, split_stride_o, split_stride_lse};
    }

    static constexpr bool kIsGroupMode = Base::kIsGroupMode;
    static constexpr bool kStoreLSE    = Base::kStoreLSE;
    // Sink tokens (sink_size, StreamingLLM) and the per-head sink logit (sink_ptr) share one
    // instance, as in the existing batch prefill kernel; sink tokens need a mask.
    static constexpr bool kHasSink = FmhaPipeline::kHasSink;
    // Tanh logits soft cap (no bias), as in the existing batch prefill kernel.
    static constexpr bool kHasLogitsSoftCap = FmhaPipeline::kHasLogitsSoftCap;
    // Elementwise bias [nhead, total_q, stride_bias] or ALiBi slopes, as in the existing kernel.
    static constexpr auto BiasEnum = FmhaPipeline::BiasEnum;
    static_assert(!kHasSink || FmhaMask::IsMasking, "sink tokens need a masked instance");
    static constexpr auto kKVLookupTable = Base::kKVLookupTable;
    // Per-tensor descales (the FP8 pipeline): q_descale * k_descale scale the scores with scale_s,
    // v_descale the pipeline's output. Applied around the pipeline call, which stays the one of
    // the other instances.
    static constexpr bool kPerTensorDescales =
        Base::QScaleEnum == BlockAttentionQuantScaleEnum::PERTENSOR;
    // The descales this kernel applies: none, or per tensor without sink logits (the sink logit is
    // divided by scale_s before the q * k fold). Other scale modes are not implemented here.
    static_assert(Base::QScaleEnum == BlockAttentionQuantScaleEnum::NO_SCALE ||
                      (kPerTensorDescales && !kHasSink),
                  "the page-tile kernel applies no descales, or per-tensor descales without sink");
    static constexpr index_t kBlockPerCu = Base::kBlockPerCu;
    static constexpr index_t kBlockSize  = Base::kBlockSize;

    static_assert(kIsGroupMode);
    // Vectorized KV cache: K page-head [D/x][P][x], V page-head [P/x][D][x] with
    // x = FmhaPipeline::kVectorSize elements per 16-byte vector (8 for 16-bit elements).
    static constexpr bool kVectorizedKV =
        FmhaPipeline::kKVMemoryLayout == BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT;
    static constexpr FmhaPageTileKVKind kKWindowKind =
        kVectorizedKV ? FmhaPageTileKVKind::kVectorizedK : FmhaPageTileKVKind::kLinear;
    static constexpr FmhaPageTileKVKind kVWindowKind =
        kVectorizedKV ? FmhaPageTileKVKind::kVectorizedV : FmhaPageTileKVKind::kLinear;
    static constexpr bool kSglangTable =
        kKVLookupTable == BlockAttentionKVCacheLookupTableEnum::SGLANG_PAGE_TABLE_1D;
    static_assert(kSglangTable ||
                  kKVLookupTable == BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D);
    // The physical allocation page may differ from the logical N128 tile (the traits gate it).
    using PageTileTraits = FmhaBatchPrefillPageTileTraits<FmhaPipeline::kPageBlockSize,
                                                          FmhaPipeline::kQKHeaddim,
                                                          FmhaPipeline::Geometry::kWaves,
                                                          FmhaPipeline::kN0>;

    // The page tile writer is a workgroup collective over exactly kWaves waves (counted in
    // waves, not threads: the host pass sees a different warp size than the device).
    static_assert((kBlockSize / get_warp_size() == PageTileTraits::kWaves ||
                   (FmhaPipeline::kM0 == 256 && FmhaPipeline::kPageBlockSize >= 64 &&
                    kBlockSize / get_warp_size() == 8)) &&
                      kBlockSize % get_warp_size() == 0,
                  "block must be 4 waves (or 8 waves on P>=64 M256)");

    // Metadata byte budget comes from the page size (32 B for P16, else 16 B).
    static constexpr index_t kPageMetadataBytes = PageTileTraits::kMetadataBytes;

    static_assert(Policy::GetLdsOffsetK0() % 16 == 0 && Policy::GetLdsOffsetK1() % 16 == 0 &&
                  Policy::GetLdsOffsetV0() % 16 == 0 && Policy::GetLdsOffsetV1() % 16 == 0);
    // P16 needs a 32-byte pending slot; every other page size keeps 16 bytes.
    static_assert(kPageMetadataBytes % 16 == 0 && kPageMetadataBytes >= 16);
    static_assert(Policy::GetLdsOffsetPageMetadata() % 16 == 0,
                  "the pending metadata slot must start 16-byte aligned");

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize()
    {
        if constexpr(!kUseAsmD64N64)
        {
            static_assert(FmhaPipeline::GetSmemSize() ==
                          Policy::GetLdsOffsetPageMetadata() + PageTileTraits::kSidebandLdsBytes);
        }
        return max(FmhaPipeline::GetSmemSize(), EpiloguePipeline::GetSmemSize());
    }

    // The LDS base is aligned explicitly: the arena sub-buffers sit at
    // 16-byte-aligned offsets and the pending metadata slot (32 B for P16) follows the
    // arena, so the arena size must be a multiple of the slot and the base must be at
    // least as aligned as the slot.
    static constexpr index_t kLdsBaseAlignmentBytes = kUseAsmD64N64 ? 256 : 32;
    static_assert(kLdsBaseAlignmentBytes % kPageMetadataBytes == 0);
    static_assert(Policy::GetLdsOffsetPageMetadata() % kPageMetadataBytes == 0,
                  "the pending metadata slot must start aligned to its own size");

    // ---- LDS residency launch contract ---------------------------------------------------
    // KNOWN LIMITATION, AVOIDED AT LAUNCH, NOT FIXED. On gfx1250 a page tile that issues two
    // TDM fragments per wave and operand (P16) was measured nondeterministic when three
    // workgroups are resident per WGP; the root cause is unknown. A kernel cannot observe
    // its own residency, so the limit is a launch contract: every launcher must request
    // GetLaunchDynamicSmemSize() bytes of dynamic LDS (CheckLaunch and MakeCheckedKernel
    // refuse less). Under the assumptions below this bounds LDS residency to
    // kMaxResidentWorkgroups without changing GetSmemSize(), the logical LDS recorded in the
    // code object; the bound is derived, not measured.
    //
    // Derived from resources, not from an instance name: nonzero only when the tile issues more
    // than one fragment per wave AND the static LDS alone would admit more than
    // kMaxResidentWorkgroups (so P16/D128, already LDS-bound at two, needs nothing). Both
    // masks are covered: P16/D64/causal is currently limited to two by its registers, but the
    // contract must not depend on that margin.
    //
    // Assumptions: 320 KiB of LDS per WGP, allocated in 2048-byte granules. The request
    // fills the reservation to a whole number of granules, so a finer granule cannot
    // re-admit a third workgroup.
    static constexpr index_t kLdsBytesPerWgp        = 320 * 1024;
    static constexpr index_t kLdsAllocGranuleBytes  = 2048;
    static constexpr index_t kMaxResidentWorkgroups = 2;
    static constexpr bool kNeedsResidencyCap        = PageTileTraits::kFragmentsPerWave > 1;
    // Smallest granule-aligned reservation for which kMaxResidentWorkgroups + 1 do not fit.
    static constexpr index_t kCappedReservationBytes =
        (kLdsBytesPerWgp / ((kMaxResidentWorkgroups + 1) * kLdsAllocGranuleBytes) + 1) *
        kLdsAllocGranuleBytes;

    CK_TILE_HOST_DEVICE static constexpr index_t GetLaunchDynamicSmemSize()
    {
        if constexpr(kNeedsResidencyCap)
            return GetSmemSize() >= kCappedReservationBytes
                       ? index_t{0}
                       : kCappedReservationBytes - GetSmemSize();
        else
            return 0;
    }

    static_assert(!kNeedsResidencyCap ||
                      (kMaxResidentWorkgroups + 1) *
                              integer_divide_ceil(GetSmemSize() + GetLaunchDynamicSmemSize(),
                                                  kLdsAllocGranuleBytes) *
                              kLdsAllocGranuleBytes >
                          kLdsBytesPerWgp,
                  "the launch contract must exclude a third resident workgroup");

    // Host-side launch contract: the dynamic LDS request above, the runtime arguments the kernel
    // specialises on (page size, head dimensions, mask direction) and the page geometry and tables
    // it relies on. The device trusts its arguments and the page table, as the other FMHA kernels
    // do: a launch that bypasses this check must meet the same contract. Call before every launch;
    // throws std::invalid_argument and launches nothing on a violation (the generated launchers
    // report it and return -1).
    CK_TILE_HOST static void CheckLaunch(const Kargs& kargs,
                                         index_t dynamic_smem_bytes,
                                         index_t nhead_q    = -1,
                                         hipStream_t stream = nullptr)
    {
        const index_t eff_nhead_q = nhead_q >= 0 ? nhead_q : kargs.num_head_q;
        auto require              = [](bool ok, const char* what) {
            if(!ok)
                throw std::invalid_argument(std::string("qr_tdm_page_tile launch contract: ") +
                                            what);
        };
        int dev_cnt = 0;
        if(hipGetDeviceCount(&dev_cnt) == hipSuccess && dev_cnt > 0)
            require(get_device_name(stream) == "gfx1250", "gfx1250 device required");
        require(static_cast<uint32_t>(kargs.seqlen_q) != kLaunchTagInvalid,
                "grid dimensions (batch/heads/max_seqlen_q/hdim) must be non-negative");
        require(dynamic_smem_bytes >= GetLaunchDynamicSmemSize(),
                "dynamic LDS request below GetLaunchDynamicSmemSize() (residency limit)");
        require(kargs.page_block_size == FmhaPipeline::kPageBlockSize,
                "page_block_size differs from the compiled page size");
        require(kargs.hdim_q == FmhaPipeline::kQKHeaddim, "hdim_q differs from the compiled D");
        require(kargs.hdim_v == FmhaPipeline::kN1, "hdim_v differs from the compiled V width");
        require(kargs.q_ptr != nullptr && kargs.k_ptr != nullptr && kargs.v_ptr != nullptr &&
                    kargs.o_ptr != nullptr,
                "q/k/v/o_ptr must not be null");
        require(eff_nhead_q > 0 && kargs.num_head_q == eff_nhead_q && kargs.nhead_ratio_qk > 0 &&
                    kargs.num_head_q % kargs.nhead_ratio_qk == 0,
                "nhead_ratio_qk must be positive (nhead_q must be a positive multiple of nhead_k)");
        require(kargs.num_total_pages > 0, "num_total_pages must be positive");
        require(kargs.stride_q >= kargs.hdim_q && kargs.stride_o >= kargs.hdim_v,
                "Q/O token stride smaller than the head dimension");
        if constexpr(!SplitPartial_)
        {
            if(eff_nhead_q > 1)
                require(kargs.nhead_stride_o >= kargs.hdim_v,
                        "per-head O stride smaller than the head dimension when nhead_q > 1");
            if constexpr(!std::is_same_v<EpiloguePipeline, DefaultRawOStoreEpilogue>)
            {
                constexpr uint64_t kBufferSrdMaxBytes = (uint64_t{1} << 31) - 16u;
                const uint64_t single_tile_span_bytes =
                    (static_cast<uint64_t>(FmhaPipeline::kM0 - 1) *
                         static_cast<uint64_t>(max(kargs.stride_o, index_t{0})) +
                     static_cast<uint64_t>(max(kargs.hdim_v, index_t{0}))) *
                    sizeof(ODataType);
                require(single_tile_span_bytes <= kBufferSrdMaxBytes,
                        "custom EpiloguePipeline requires single-tile O span < 2 GiB");
            }
        }
        require(kargs.stride_q % FmhaPipeline::kAlignmentQ == 0,
                "Q token stride not a multiple of the vector alignment");
        if constexpr(!kVectorizedKV)
            require(kargs.stride_k >= kargs.hdim_q && kargs.stride_v >= kargs.hdim_v,
                    "K/V token stride smaller than the head dimension");
        if constexpr(kSglangTable)
        {
            require(kargs.page_table.kv_indptr != nullptr, "kv_indptr is null");
            require(kargs.page_table.kv_page_indices != nullptr, "kv_page_indices is null");
            require(kargs.page_table.kv_last_page_lens != nullptr, "kv_last_page_lens is null");
        }
        else
        {
            require(kargs.page_table.seqlen_k_ptr != nullptr, "seqlen_k_ptr is null");
            require(kargs.page_table.block_table_ptr != nullptr, "block_table_ptr is null");
            require(kargs.page_table.batch_stride_block_table > 0,
                    "batch_stride_block_table must be positive");
        }
        require(kargs.seqstart_q_ptr != nullptr, "seqstart_q_ptr is null");
        if constexpr(kStoreLSE)
        {
            require(kargs.lse_ptr != nullptr, "lse_ptr is null");
            if constexpr(!SplitPartial_)
            {
                if(eff_nhead_q > 1)
                    require(kargs.nhead_stride_lse > 0,
                            "per-head LSE stride must be positive when nhead_q > 1");
            }
        }
        if constexpr(kVectorizedKV)
        {
            // The token stride is implied by the layout: stride_k/stride_v are not read, but they
            // must be positive as in the linear layout. A page-head holds P x D elements.
            require(kargs.stride_k > 0 && kargs.stride_v > 0, "K/V token stride not positive");
            require(static_cast<long_index_t>(kargs.batch_stride_k) >=
                            static_cast<long_index_t>(FmhaPipeline::kPageBlockSize) *
                                kargs.hdim_q &&
                        static_cast<long_index_t>(kargs.batch_stride_v) >=
                            static_cast<long_index_t>(FmhaPipeline::kPageBlockSize) * kargs.hdim_v,
                    "page stride smaller than one vectorized page-head");
            constexpr index_t kVec = FmhaPipeline::kVectorSize;
            // The message is formed only on refusal (CheckLaunch runs before every launch).
            if(kargs.batch_stride_k % kVec != 0 || kargs.batch_stride_v % kVec != 0 ||
               kargs.nhead_stride_k % kVec != 0 || kargs.nhead_stride_v % kVec != 0)
                require(false,
                        ("vectorized K/V page or head stride not a multiple of " +
                         std::to_string(kVec) + " elements")
                            .c_str());
        }
        else
        {
            require(
                static_cast<long_index_t>(kargs.batch_stride_k) >=
                        static_cast<long_index_t>(FmhaPipeline::kPageBlockSize) * kargs.stride_k &&
                    static_cast<long_index_t>(kargs.batch_stride_v) >=
                        static_cast<long_index_t>(FmhaPipeline::kPageBlockSize) * kargs.stride_v,
                "page stride smaller than page_block_size token rows");
            require(kargs.stride_k % FmhaPipeline::kAlignmentK == 0 &&
                        kargs.stride_v % FmhaPipeline::kAlignmentV == 0,
                    "K/V token stride not a multiple of the vector alignment");
        }
        if constexpr(FmhaMask::IsMasking)
        {
            // Any left/right window (a negative size is unbounded); the corner follows
            // mask_type as in the existing batch prefill kernel (top-left, else bottom-right).
            require(kargs.mask_type != GenericAttentionMaskEnum::NO_MASK,
                    "a masked instance needs a mask type");
            if constexpr(kHasSink)
                require(kargs.sink_size >= 0, "sink_size must not be negative");
            // The KV split takes no mask or a bottom-right mask without a left window: the
            // dispatch routes only those to it, and this check refuses the rest. The device shifts
            // each sequence's window to its split's key range, a shift that depends on that
            // sequence's KV length; it keeps the general shift, which is exact for these masks.
            // D64 M128xN64 Occ=4 ASM splits per-WG active KV tiles directly and also supports
            // bottom-right sliding windows (window_size_left >= 0).
            if constexpr(KvSplits_ == 2 || SplitPartial_)
            {
                if constexpr(SplitPartial_ && kUseAsmD64M128N64)
                    require(kargs.mask_type != GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT,
                            "the KV split takes bottom-right masks");
                else
                    require(kargs.mask_type != GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT &&
                                kargs.window_size_left < 0,
                            "the KV split takes bottom-right masks without a left window");
            }
        }
        if constexpr(!kHasSink)
        {
            if constexpr(detail::fmha_page_tile_has_sink_size<Kargs>::value)
                require(kargs.sink_size == 0, "sink tokens need a sink instance");
            require(kargs.sink_ptr == nullptr, "sink logits need a sink instance");
        }
        if constexpr(kHasLogitsSoftCap)
            require(kargs.logits_soft_cap > 0.f, "a soft-cap instance needs logits_soft_cap > 0");
        if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS)
            require(kargs.bias_ptr != nullptr, "an elementwise-bias instance needs bias_ptr");
        if constexpr(BiasEnum == BlockAttentionBiasEnum::ALIBI)
            require(kargs.alibi_slope_ptr != nullptr, "an ALiBi instance needs the slopes");
        if constexpr(kPerTensorDescales)
            require(kargs.q_descale_ptr != nullptr && kargs.k_descale_ptr != nullptr &&
                        kargs.v_descale_ptr != nullptr,
                    "a per-tensor descale instance needs q/k/v_descale_ptr");
        if constexpr(KvSplits_ == 2)
        {
            require(kargs.split_stride_o > 0 && kargs.split_stride_lse > 0,
                    "the KV split needs the workspace's split strides");
            if(eff_nhead_q > 1)
                require(kargs.nhead_stride_o >= kargs.hdim_v && kargs.nhead_stride_lse > 0,
                        "per-head LSE stride must be positive when nhead_q > 1");
        }
        if constexpr(HasQTileOffset_)
        {
            require(kargs.q_tile_offset >= 0, "q_tile_offset must be non-negative");
        }
        if constexpr(SplitPartial_)
        {
            require(kargs.partial_o_ptr != nullptr && kargs.partial_lse_ptr != nullptr,
                    "runtime split partial_o_ptr/partial_lse_ptr must not be null");
            require(kargs.num_splits >= 2 && kargs.ws_seq_stride > 0 && kargs.q_row_limit >= 0,
                    "runtime split num_splits/ws_seq_stride/q_row_limit must be valid");
            require(kargs.stride_o_acc >= kargs.hdim_v && kargs.split_stride_o > 0 &&
                        kargs.split_stride_lse > 0,
                    "runtime split workspace strides must be positive");
            if(eff_nhead_q > 1)
                require(
                    kargs.nhead_stride_o_acc >= kargs.hdim_v && kargs.nhead_stride_lse > 0,
                    "runtime split per-head workspace strides must be positive when nhead_q > 1");
            if constexpr(kUseAsmD64N64)
            {
                require((reinterpret_cast<uintptr_t>(kargs.partial_o_ptr) & 15u) == 0u,
                        "D64 N64 ASM SplitPartial requires 16-byte aligned partial_o_ptr");
                require(kargs.stride_o_acc % 8 == 0 && kargs.nhead_stride_o_acc == kargs.hdim_v,
                        "D64 N64 ASM SplitPartial requires 8-elem aligned stride_o_acc and "
                        "contiguous head workspace");
                if constexpr(kUseAsmD64M128N64)
                    require(kargs.stride_o_acc <= 8388607,
                            "D64 M128xN64 ASM SplitPartial requires stride_o_acc <= 8388607");
            }
        }
        if constexpr(kUseAsmD64N64)
        {
            require((reinterpret_cast<uintptr_t>(kargs.q_ptr) & 15u) == 0u &&
                        (reinterpret_cast<uintptr_t>(kargs.k_ptr) & 15u) == 0u &&
                        (reinterpret_cast<uintptr_t>(kargs.v_ptr) & 15u) == 0u &&
                        (reinterpret_cast<uintptr_t>(kargs.o_ptr) & 15u) == 0u,
                    "D64 N64 ASM requires 16-byte aligned q/k/v/o pointers");
            require(kargs.stride_q % 8 == 0 && kargs.stride_o % 8 == 0 &&
                        kargs.batch_stride_k % 8 == 0 && kargs.batch_stride_v % 8 == 0,
                    "D64 N64 ASM requires 8-element aligned Q/O/page strides");
            if constexpr(kUseAsmD64M128N64)
                require(kargs.stride_o <= 8388607, "D64 M128xN64 ASM requires stride_o <= 8388607");
            const index_t eff_nhead_k = eff_nhead_q / kargs.nhead_ratio_qk;
            if(eff_nhead_q > 1)
                require(kargs.nhead_stride_q % 8 == 0 && kargs.nhead_stride_o % 8 == 0,
                        "D64 N64 ASM requires 8-element aligned Q/O head strides");
            if(eff_nhead_k > 1)
                require(kargs.nhead_stride_k % 8 == 0 && kargs.nhead_stride_v % 8 == 0,
                        "D64 N64 ASM requires 8-element aligned K/V head strides");
            if constexpr(!kVectorizedKV)
            {
                constexpr index_t kMaxLinKvStride = 33554431;
                require(kargs.stride_k % 8 == 0 && kargs.stride_v % 8 == 0 &&
                            kargs.stride_k <= kMaxLinKvStride && kargs.stride_v <= kMaxLinKvStride,
                        "D64 N64 ASM linear KV requires 8-element aligned stride <= 33554431");
            }
            const uint32_t raw_tag = static_cast<uint32_t>(kargs.seqlen_q);
            if((raw_tag & 0xFFFF0000u) == kLaunchTagMagic && (raw_tag & 0xFFu) > 0u)
                require(kargs.nhead_stride_q == kargs.hdim_q &&
                            kargs.nhead_stride_o == kargs.hdim_v,
                        "D64 N64 ASM packed Q/O requires contiguous head strides");
        }
    }

    // Checked launch path: owns the dynamic LDS request, so a launcher cannot issue a value
    // other than GetLaunchDynamicSmemSize(), and runs CheckLaunch before anything is issued.
    // Returns the ck_tile launch functor for launch_kernel().
    CK_TILE_HOST static auto
    MakeCheckedKernel(const Kargs& kargs, dim3 grids, hipStream_t stream = nullptr)
    {
        if(grids.x == 0 || grids.y == 0 || grids.z == 0 || grids.x > 0x7fffffffu ||
           grids.y > 0x7fffffffu || grids.z > 0x7fffffffu)
            throw std::invalid_argument(
                "qr_tdm_page_tile launch contract: grid dimensions must be positive");
        CheckLaunch(kargs, GetLaunchDynamicSmemSize(), kargs.num_head_q, stream);
        const uint32_t raw_tag = static_cast<uint32_t>(kargs.seqlen_q);
        if((raw_tag & 0xFFFF0000u) == kLaunchTagMagic)
        {
            if(kUseAsmD64M256N64 && ((raw_tag & kLaunchTagCluster4) != 0u) &&
               ((grids.x % 4u) != 0u))
                throw std::invalid_argument(
                    "qr_tdm_page_tile launch contract: cluster4 launch requires grids.x % 4 == 0");
            const index_t gm = static_cast<index_t>((raw_tag >> 8u) & kLaunchTagGridModeMask);
            if(gm == kGridModeGroupWgpL2)
            {
                const uint64_t total_wgs = static_cast<uint64_t>(grids.x) * grids.y * grids.z;
                const bool valid_total   = total_wgs == FmhaFwdGroupWgpL2Config::kSingleWaveWgs ||
                                         total_wgs == FmhaFwdGroupWgpL2Config::kMultiWaveWgs;
                if(!kSupportsGroupWgpL2 || grids.x != static_cast<uint32_t>(kargs.num_head_q) ||
                   !valid_total)
                    throw std::invalid_argument(
                        "qr_tdm_page_tile launch contract: invalid GroupWgpL2 grid");
            }
            if(gm == kGridModeM256Stream || gm == kGridModeM256Stream256Cu)
            {
                if(!kSupportsM256StreamOrder ||
                   grids.x != static_cast<uint32_t>(kargs.num_head_q) || grids.y == 0u ||
                   grids.z == 0u)
                    throw std::invalid_argument(
                        "qr_tdm_page_tile launch contract: invalid M256 stream grid");
            }
        }
        const bool launch_hc4 =
            kUseAsmD64M256N64 && ((raw_tag & 0xFFFF0000u) == kLaunchTagMagic) &&
            ((raw_tag & kLaunchTagCluster4) != 0u);
        const dim3 bdim          = BlockSize();
        const std::size_t smem_b = GetLaunchDynamicSmemSize();
        return [=](const stream_config& s_cfg) {
            if(launch_hc4)
            {
                static const hipFunction_t cached_fn = []() {
                    hipFunction_t fn = nullptr;
                    const void* sym  = reinterpret_cast<const void*>(
                        &kentry<gfx125_t, kBlockPerCu, FmhaBatchPrefillQrTdmPageTileKernel, Kargs>);
                    HIP_CHECK_ERROR(hipGetFuncBySymbol(&fn, sym));
                    return fn;
                }();
                hipLaunchAttribute attrs[1];
                attrs[0].id               = hipLaunchAttributeClusterDimension;
                attrs[0].val.clusterDim.x = 4u;
                attrs[0].val.clusterDim.y = 1u;
                attrs[0].val.clusterDim.z = 1u;
                HIP_LAUNCH_CONFIG cfg{};
                cfg.gridDimX       = grids.x;
                cfg.gridDimY       = grids.y;
                cfg.gridDimZ       = grids.z;
                cfg.blockDimX      = bdim.x;
                cfg.blockDimY      = bdim.y;
                cfg.blockDimZ      = bdim.z;
                cfg.sharedMemBytes = static_cast<unsigned int>(smem_b);
                cfg.hStream        = s_cfg.stream_id_;
                cfg.attrs          = attrs;
                cfg.numAttrs       = 1;
                Kargs k_copy       = kargs;
                void* params[]     = {&k_copy};
                HIP_CHECK_ERROR(hipDrvLaunchKernelEx(&cfg, cached_fn, params, nullptr));
            }
            else
            {
                make_kernel<kBlockPerCu, gfx125_t>(
                    FmhaBatchPrefillQrTdmPageTileKernel{}, grids, bdim, smem_b, kargs)(s_cfg);
            }
        };
    }

    static constexpr bool kSupportsRuntimeSplitLaunch =
        detail::fmha_page_tile_has_make_lse_block_tile<FmhaPipeline>::value && KvSplits_ == 1 &&
        QueryTailRows_ == 0 && !kIsM256ThreeSlot &&
        (FmhaPipeline::kN0 == 128 || kUseAsmD64N64) && !kSglangTable && !kPerTensorDescales &&
        !kHasLogitsSoftCap && !kStoreLSE && !kHasSink &&
        BiasEnum == BlockAttentionBiasEnum::NO_BIAS &&
        std::is_same_v<EpiloguePipeline, DefaultRawOStoreEpilogue>;

    CK_TILE_HOST static index_t GetCachedDeviceCus(hipStream_t stream = nullptr)
    {
        const auto [cus, _xccs] = GetFmhaFwdCuXccTopology(stream);
        return cus > 0u ? static_cast<index_t>(cus) : index_t{256};
    }

    CK_TILE_HOST static bool IsStreamCapturing(hipStream_t stream)
    {
        hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
        const hipError_t err              = hipStreamIsCapturing(stream, &cap_status);
        if(err == hipSuccess)
            return cap_status != hipStreamCaptureStatusNone;
        return err == hipErrorStreamCaptureImplicit;
    }

    CK_TILE_HOST static size_t ComputeSplitWorkspaceBytes(index_t batch,
                                                          index_t num_head_q,
                                                          index_t ws_seq_stride,
                                                          index_t num_splits,
                                                          size_t* out_o_bytes = nullptr)
    {
        const long_index_t ws_rows    = static_cast<long_index_t>(batch) * ws_seq_stride;
        const index_t stride_o_acc    = num_head_q * FmhaPipeline::kN1;
        const long_index_t sp_str_o   = ws_rows * stride_o_acc;
        const long_index_t sp_str_lse = static_cast<long_index_t>(num_head_q) * ws_rows;
        const size_t o_bytes =
            ((static_cast<size_t>(num_splits) * sp_str_o * sizeof(float)) + 255u) & ~size_t{255u};
        const size_t lse_bytes =
            ((static_cast<size_t>(num_splits) * sp_str_lse * sizeof(float)) + 255u) & ~size_t{255u};
        if(out_o_bytes != nullptr)
            *out_o_bytes = o_bytes;
        return o_bytes + lse_bytes;
    }

    template <typename SplitKernelFunctor, typename MergeKernelFunctor>
    struct PreparedRuntimeSplit
    {
        SplitKernelFunctor split_kernel;
        MergeKernelFunctor merge_kernel;
        detail::FmhaBatchPrefillSplitWorkspaceLease ws_lease;
    };

    template <index_t MergeRowsPerHw = 1>
    CK_TILE_HOST static auto PrepareRuntimeSplit(const stream_config& s,
                                                 const typename Base::Kargs& base_kargs,
                                                 index_t batch,
                                                 index_t active_q_rows,
                                                 index_t q_row_limit,
                                                 index_t pack_shift,
                                                 index_t num_splits,
                                                 bool chunk_outer_grid    = false,
                                                 void* external_ws_ptr    = nullptr,
                                                 size_t external_ws_bytes = 0)
    {
        if(batch <= 0 || active_q_rows <= 0 || num_splits < 2)
            throw std::invalid_argument("qr_tdm_page_tile launch contract: runtime split requires "
                                        "positive batch/active_q_rows and num_splits >= 2");
        const index_t q_tile_rows = FmhaPipeline::kM0 >> pack_shift;
        const index_t active_m    = ck_tile::integer_divide_ceil(active_q_rows, q_tile_rows);
        const index_t num_n = ck_tile::integer_divide_ceil(base_kargs.hdim_v, FmhaPipeline::kN1);
        const index_t eff_heads  = base_kargs.num_head_q >> pack_shift;
        const index_t ratio      = max(base_kargs.nhead_ratio_qk, index_t{1});
        const index_t nhead_k    = max(base_kargs.num_head_q / ratio, index_t{1});
        const index_t sub_per_kv = max(ratio >> pack_shift, index_t{1});
        const bool use_gm1 =
            chunk_outer_grid && (nhead_k > 0) && (eff_heads == nhead_k * sub_per_kv);
        const dim3 split_grids =
            use_gm1 ? dim3(sub_per_kv * active_m * num_n, nhead_k, batch * num_splits)
                    : dim3(eff_heads, batch * num_splits, active_m * num_n);

        const index_t ws_seq_stride   = q_row_limit > 0 ? q_row_limit : active_q_rows;
        const long_index_t ws_rows    = static_cast<long_index_t>(batch) * ws_seq_stride;
        const index_t stride_o_acc    = base_kargs.num_head_q * FmhaPipeline::kN1;
        const index_t nhead_stride_oa = FmhaPipeline::kN1;
        const long_index_t sp_str_o   = ws_rows * stride_o_acc;
        const long_index_t nh_str_lse = ws_rows;
        const long_index_t sp_str_lse = static_cast<long_index_t>(base_kargs.num_head_q) * ws_rows;

        size_t o_bytes          = 0;
        const size_t total_ws_b = ComputeSplitWorkspaceBytes(
            batch, base_kargs.num_head_q, ws_seq_stride, num_splits, &o_bytes);
        if(external_ws_ptr != nullptr)
        {
            constexpr std::size_t kWsAlign = kUseAsmD64N64 ? 16u : alignof(float);
            if(reinterpret_cast<uintptr_t>(external_ws_ptr) % kWsAlign != 0)
                throw std::invalid_argument(
                    kUseAsmD64N64
                        ? "qr_tdm_page_tile launch contract: o_acc_ptr must be 16-byte aligned"
                        : "qr_tdm_page_tile launch contract: o_acc_ptr must be 4-byte aligned");
            if(external_ws_bytes > 0 && external_ws_bytes < total_ws_b)
                throw std::invalid_argument("qr_tdm_page_tile launch contract: o_acc_bytes smaller "
                                            "than required runtime split workspace");
        }
        else if(external_ws_bytes > 0)
            throw std::invalid_argument("qr_tdm_page_tile launch contract: o_acc_bytes > 0 "
                                        "requires non-null o_acc_ptr");

        typename Base::Kargs sk_base = base_kargs;
        const uint32_t gm_bits       = use_gm1 ? (1u << 8u) : 0u;
        const uint32_t sk_hc_bit =
            (kUseAsmD64M256N64 && use_gm1 && pack_shift == 1 && sub_per_kv == 4 &&
             (split_grids.x % 4u) == 0u)
                ? kLaunchTagCluster4
                : 0u;
        sk_base.seqlen_q =
            static_cast<index_t>(kLaunchTagMagic | sk_hc_bit | gm_bits |
                                 static_cast<uint32_t>(pack_shift));

        using SplitKernel = FmhaBatchPrefillQrTdmPageTileKernel<FmhaPipeline_,
                                                                EpiloguePipeline_,
                                                                KvSplits_,
                                                                QueryTailRows_,
                                                                false,
                                                                true,
                                                                QPrescaled_,
                                                                GuardedMax_>;
        using MergeKernel =
            FmhaBatchPrefillSplitMergeNKernel<ODataType, FmhaPipeline::kN1, MergeRowsPerHw>;
        const index_t merge_rows = q_row_limit > 0 ? q_row_limit : active_q_rows;

        // Validate SplitKernel and MergeKernel launch contracts BEFORE allocating or leasing any
        // internal hipMalloc workspace or recording stream events.
        float* const probe_ptr = external_ws_ptr != nullptr
                                     ? static_cast<float*>(external_ws_ptr)
                                     : reinterpret_cast<float*>(uintptr_t{256});
        typename SplitKernel::Kargs sk_probe{sk_base,
                                             probe_ptr,
                                             probe_ptr,
                                             num_splits,
                                             ws_seq_stride,
                                             q_row_limit,
                                             stride_o_acc,
                                             nhead_stride_oa,
                                             sp_str_o,
                                             nh_str_lse,
                                             sp_str_lse};
        if(split_grids.x > 0x7fffffffu || split_grids.y > 0x7fffffffu ||
           split_grids.z > 0x7fffffffu)
            throw std::invalid_argument(
                "qr_tdm_page_tile launch contract: split grid dimensions must be non-negative");
        SplitKernel::CheckLaunch(
            sk_probe, SplitKernel::GetLaunchDynamicSmemSize(), sk_probe.num_head_q, s.stream_id_);
        typename MergeKernel::Kargs mk_probe{probe_ptr,
                                             probe_ptr,
                                             base_kargs.o_ptr,
                                             base_kargs.seqstart_q_ptr,
                                             base_kargs.num_head_q,
                                             num_splits,
                                             ws_seq_stride,
                                             q_row_limit,
                                             stride_o_acc,
                                             nhead_stride_oa,
                                             sp_str_o,
                                             nh_str_lse,
                                             sp_str_lse,
                                             base_kargs.stride_o,
                                             base_kargs.nhead_stride_o};
        MergeKernel::CheckLaunch(mk_probe, batch, merge_rows);

        detail::FmhaBatchPrefillSplitWorkspaceLease ws_lease{};
        float* po_ptr   = nullptr;
        float* plse_ptr = nullptr;
        if(external_ws_ptr != nullptr)
        {
            po_ptr   = static_cast<float*>(external_ws_ptr);
            plse_ptr = reinterpret_cast<float*>(static_cast<char*>(external_ws_ptr) + o_bytes);
        }
        else
        {
            ws_lease = detail::AcquireFmhaBatchPrefillSplitWorkspace(s.stream_id_, total_ws_b);
            po_ptr   = ws_lease.ptr;
            plse_ptr = reinterpret_cast<float*>(reinterpret_cast<char*>(ws_lease.ptr) + o_bytes);
        }

        typename SplitKernel::Kargs sk{sk_base,
                                       po_ptr,
                                       plse_ptr,
                                       num_splits,
                                       ws_seq_stride,
                                       q_row_limit,
                                       stride_o_acc,
                                       nhead_stride_oa,
                                       sp_str_o,
                                       nh_str_lse,
                                       sp_str_lse};
        auto split_kernel = SplitKernel::MakeCheckedKernel(sk, split_grids, s.stream_id_);

        typename MergeKernel::Kargs mk{po_ptr,
                                       plse_ptr,
                                       base_kargs.o_ptr,
                                       base_kargs.seqstart_q_ptr,
                                       base_kargs.num_head_q,
                                       num_splits,
                                       ws_seq_stride,
                                       q_row_limit,
                                       stride_o_acc,
                                       nhead_stride_oa,
                                       sp_str_o,
                                       nh_str_lse,
                                       sp_str_lse,
                                       base_kargs.stride_o,
                                       base_kargs.nhead_stride_o};
        auto merge_kernel = MergeKernel::MakeCheckedKernel(mk, batch, merge_rows);
        return PreparedRuntimeSplit<decltype(split_kernel), decltype(merge_kernel)>{
            std::move(split_kernel), std::move(merge_kernel), std::move(ws_lease)};
    }

    CK_TILE_HOST static bool
    ShouldUseMergeRows2(hipStream_t stream, index_t batch, index_t nhead, index_t merge_rows)
    {
        if constexpr((FmhaPipeline::kN1 % 64) != 0)
            return false;
        const index_t cus = max(GetCachedDeviceCus(stream), index_t{1});
        const int64_t r2_wgs =
            static_cast<int64_t>(ck_tile::integer_divide_ceil(merge_rows, index_t{16})) * nhead *
            batch;
        return r2_wgs >= static_cast<int64_t>(8) * cus;
    }

    CK_TILE_HOST static float LaunchRuntimeSplit(const stream_config& s,
                                                 const typename Base::Kargs& base_kargs,
                                                 index_t batch,
                                                 index_t active_q_rows,
                                                 index_t q_row_limit,
                                                 index_t pack_shift,
                                                 index_t num_splits,
                                                 bool chunk_outer_grid    = false,
                                                 void* external_ws_ptr    = nullptr,
                                                 size_t external_ws_bytes = 0)
    {
        const index_t merge_rows = q_row_limit > 0 ? q_row_limit : active_q_rows;
        if(ShouldUseMergeRows2(s.stream_id_, batch, base_kargs.num_head_q, merge_rows))
        {
            auto prepared       = PrepareRuntimeSplit<2>(s,
                                                   base_kargs,
                                                   batch,
                                                   active_q_rows,
                                                   q_row_limit,
                                                   pack_shift,
                                                   num_splits,
                                                   chunk_outer_grid,
                                                   external_ws_ptr,
                                                   external_ws_bytes);
            const float elapsed = launch_kernel(s, prepared.split_kernel, prepared.merge_kernel);
            prepared.ws_lease.Release();
            return elapsed;
        }
        auto prepared       = PrepareRuntimeSplit<1>(s,
                                               base_kargs,
                                               batch,
                                               active_q_rows,
                                               q_row_limit,
                                               pack_shift,
                                               num_splits,
                                               chunk_outer_grid,
                                               external_ws_ptr,
                                               external_ws_bytes);
        const float elapsed = launch_kernel(s, prepared.split_kernel, prepared.merge_kernel);
        prepared.ws_lease.Release();
        return elapsed;
    }

    struct SplitPlan
    {
        index_t kind         = 0; // 0: none, 1: full split, 2: 2D tail split
        index_t num_splits   = 1;
        index_t tail_q_tiles = 0;
        index_t pack_shift   = 0;
        index_t grid_mode    = 0;
        bool chunk_outer     = false;
    };

    // Resolve (pack_shift, grid_mode) consistently whether kargs was tagged by 6-arg GridSize
    // or constructed directly via MakeKargs (untagged seqlen_q == -1).
    CK_TILE_HOST static auto ResolveLaunchTagOrDerive(const Kargs& kargs,
                                                      index_t batch,
                                                      index_t max_seqlen_q,
                                                      index_t max_seqlen_k,
                                                      hipStream_t stream = nullptr)
    {
        const uint32_t raw_tag = static_cast<uint32_t>(kargs.seqlen_q);
        if((raw_tag & 0xFFFF0000u) == kLaunchTagMagic)
        {
            return ck_tile::make_tuple(static_cast<index_t>(raw_tag & 0xFFu),
                                       static_cast<index_t>((raw_tag >> 8u) & kLaunchTagGridModeMask));
        }
        if(raw_tag == kLaunchTagInvalid || batch <= 0 || max_seqlen_q <= 0 || kargs.num_head_q <= 0)
            return ck_tile::make_tuple(index_t{0}, index_t{0});
        Kargs tmp = kargs;
        (void)GridSize(
            batch, kargs.num_head_q, max_seqlen_q, kargs.hdim_v, max_seqlen_k, tmp, stream);
        const uint32_t derived = static_cast<uint32_t>(tmp.seqlen_q);
        if((derived & 0xFFFF0000u) != kLaunchTagMagic)
            return ck_tile::make_tuple(index_t{0}, index_t{0});
        return ck_tile::make_tuple(static_cast<index_t>(derived & 0xFFu),
                                   static_cast<index_t>((derived >> 8u) & kLaunchTagGridModeMask));
    }

    CK_TILE_HOST static SplitPlan ComputeRuntimeSplitPlan(const Kargs& kargs,
                                                          index_t batch,
                                                          index_t max_seqlen_q,
                                                          index_t max_seqlen_k,
                                                          hipStream_t stream = nullptr)
    {
        SplitPlan plan{};
        if constexpr(!(kSupportsRuntimeSplitLaunch && !HasQTileOffset_ && !SplitPartial_))
            return plan;

        const bool can_kv_split = [&]() {
            if constexpr(FmhaMask::IsMasking)
            {
                const bool valid_br_causal =
                    batch > 0 && max_seqlen_q > 0 && max_seqlen_k >= 4096 &&
                    kargs.mask_type != GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT &&
                    kargs.mask_type != GenericAttentionMaskEnum::NO_MASK &&
                    kargs.window_size_right == 0;
                if constexpr(kUseAsmD64M128N64)
                    return valid_br_causal;
                else
                    return valid_br_causal && kargs.window_size_left < 0;
            }
            else
                return batch > 0 && max_seqlen_q > 0 && max_seqlen_k >= 4096;
        }();
        if(!can_kv_split)
            return plan;

        const auto [pack_shift, grid_mode] =
            ResolveLaunchTagOrDerive(kargs, batch, max_seqlen_q, max_seqlen_k, stream);
        plan.pack_shift = pack_shift;
        plan.grid_mode  = grid_mode;

        const index_t cus         = GetCachedDeviceCus(stream);
        const index_t q_tile_rows = FmhaPipeline::kM0 >> pack_shift;
        const index_t num_m       = ck_tile::integer_divide_ceil(max_seqlen_q, q_tile_rows);
        const index_t num_n       = ck_tile::integer_divide_ceil(kargs.hdim_v, FmhaPipeline::kN1);
        const index_t eff_heads   = kargs.num_head_q >> pack_shift;
        const index_t wgs_per_q_tile = batch * eff_heads * num_n;
        const index_t base_wgs       = wgs_per_q_tile * num_m;
        const index_t kv_tiles = ck_tile::integer_divide_ceil(max_seqlen_k, FmhaPipeline::kN0);
        const index_t prefix   = max_seqlen_k - max_seqlen_q;

        if constexpr(kUseAsmD64M256N64)
        {
            // Exact 100%-wave-fill Split-KV / 2D Tail-Split for 4-wave D64 M256xN64 Occ=2
            // (slots = 2 * cus: 192 on 96-CU DPX, 512 on 256-CU SPX). Always uses chunk_outer =
            // true so each KV split chunk stays resident in MALL/L2.
            const index_t slots    = max(index_t{2} * cus, index_t{1});
            auto pick_exact_splits = [&](index_t rem_wgs) -> index_t {
                const index_t max_s = min(index_t{12}, kv_tiles / 8);
                if(rem_wgs <= 0 || max_s < 2)
                    return 1;
                constexpr index_t kCand[] = {2, 3, 4, 6, 8, 9, 12};
                index_t chosen            = 0;
                for(index_t cand : kCand)
                {
                    if(cand <= max_s && ((rem_wgs * cand) % slots) == 0)
                    {
                        chosen = cand;
                        break;
                    }
                }
                if(chosen < 2)
                {
                    // Avoid degenerate fallback splits where ceil(rem_wgs * s / slots) >= s
                    // (zero wave-count reduction over unsplit) or where a small-grid split
                    // overshoots 1 full wave unnecessarily. Minimize effective wave time
                    // ceil(rem_wgs * s / slots) / s, capping multi-wave non-exact splits at 6
                    // with >= 25% theoretical wave reduction to stay L2-friendly.
                    index_t best_s          = 1;
                    index_t best_waves      = 1;
                    const index_t cap_multi = min(max_s, index_t{6});
                    for(index_t s = 2; s <= max_s; ++s)
                    {
                        const index_t waves = ck_tile::integer_divide_ceil(rem_wgs * s, slots);
                        if(waves == 1)
                        {
                            if(waves * best_s < best_waves * s)
                            {
                                best_s     = s;
                                best_waves = waves;
                            }
                        }
                        else if(s <= cap_multi && waves < s && waves * 4 <= 3 * s &&
                                waves * best_s < best_waves * s)
                        {
                            best_s     = s;
                            best_waves = waves;
                        }
                    }
                    chosen = best_s;
                }
                if(chosen < 2)
                    return 1;
                const index_t tiles_sp = ck_tile::integer_divide_ceil(kv_tiles, chosen);
                return ck_tile::integer_divide_ceil(kv_tiles, tiles_sp);
            };
            auto normalize_splits = [&](index_t target_s) -> index_t {
                const index_t s_clamped = min(target_s, kv_tiles / 8);
                if(s_clamped < 2)
                    return 1;
                const index_t tiles_sp = ck_tile::integer_divide_ceil(kv_tiles, s_clamped);
                return ck_tile::integer_divide_ceil(kv_tiles, tiles_sp);
            };

            if(base_wgs > 0 && prefix >= 16384 && kv_tiles >= 64)
            {
                if(base_wgs < slots)
                {
                    const index_t s_final = [&]() -> index_t {
                        if(cus <= 128)
                            return pick_exact_splits(base_wgs);
                        const index_t s_min = pick_exact_splits(base_wgs);
                        return (base_wgs == 256 && prefix >= 65536) ? normalize_splits(4) : s_min;
                    }();
                    if(s_final >= 2)
                    {
                        plan.kind        = 1;
                        plan.num_splits  = s_final;
                        plan.chunk_outer = true;
                        return plan;
                    }
                }
                // On 96-CU, when main holds >= 2 full waves (base_wgs - rem >= 2 * slots, e.g.
                // base_wgs = 512 -> main = 384, tail = 128 x S=3), prefer 2D Tail-Split over full
                // S=3 split: cuts FP32 workspace & merge traffic 4x and halves total WGs (+2.5-4.6%
                // on both q_prescaled=false and true). Keep Full-Split S=3 for 1-main-wave grids
                // (base_wgs = 256) where chunk-outer MALL reuse beats a 1-wave causal straggler.
                if(cus <= 128 && base_wgs > slots && (base_wgs % slots) != 0 &&
                   base_wgs <= 256 && prefix >= 16384)
                {
                    const index_t s_final = pick_exact_splits(base_wgs);
                    if(s_final >= 2 && s_final <= 3 && ((base_wgs * s_final) % slots) == 0)
                    {
                        plan.kind        = 1;
                        plan.num_splits  = s_final;
                        plan.chunk_outer = true;
                        return plan;
                    }
                }
                if(base_wgs >= slots)
                {
                    const index_t rem = base_wgs % slots;
                    if(rem > 0 && (rem % wgs_per_q_tile) == 0 && (rem * 4 <= slots * 3) &&
                       (cus > 128 || (prefix >= 24576 && prefix >= 2 * max_seqlen_q)))
                    {
                        const index_t tail_q_tiles = rem / wgs_per_q_tile;
                        const index_t main_q_tiles = num_m - tail_q_tiles;
                        const index_t tail_splits  = pick_exact_splits(rem);
                        if(main_q_tiles > 0 && tail_q_tiles > 0 && tail_splits >= 2 &&
                           (cus > 128 || ((rem * tail_splits) % slots) == 0))
                        {
                            plan.kind         = 2;
                            plan.num_splits   = tail_splits;
                            plan.tail_q_tiles = tail_q_tiles;
                            plan.chunk_outer  = true;
                            return plan;
                        }
                    }
                }
                if(cus <= 128 && base_wgs > slots && (base_wgs % slots) != 0 &&
                   base_wgs <= 512 && prefix >= 32768)
                {
                    const index_t s_final = pick_exact_splits(base_wgs);
                    if(s_final >= 2 && s_final <= 3 && ((base_wgs * s_final) % slots) == 0)
                    {
                        plan.kind        = 1;
                        plan.num_splits  = s_final;
                        plan.chunk_outer = true;
                        return plan;
                    }
                }
            }
            else if(base_wgs > 0 && base_wgs < cus && prefix >= 4096 && kv_tiles >= 32)
            {
                const index_t s_final = pick_exact_splits(base_wgs);
                if(s_final >= 2)
                {
                    plan.kind        = 1;
                    plan.num_splits  = s_final;
                    plan.chunk_outer = true;
                    return plan;
                }
            }
            return plan;
        }
        if constexpr(kUseAsmD64M128N64)
        {
            // Per-WG active-KV Split-KV planner for 4-wave D64 M128xN64 Occ=4 ASM.
            // Supports both full-causal/unmasked and SWA small grids (base_wgs < cus), plus
            // partial-wave non-SWA grids (cus <= base_wgs < 2 * cus) to fill Occ=4 slots.
            const bool is_swa = [&]() {
                if constexpr(FmhaMask::IsMasking)
                    return kargs.window_size_left >= 0;
                else
                    return false;
            }();
            const index_t eff_kv_len = [&]() {
                if constexpr(FmhaMask::IsMasking)
                {
                    if(kargs.window_size_left >= 0)
                    {
                        const int64_t span = static_cast<int64_t>(kargs.window_size_left) + 1 +
                                             static_cast<int64_t>(q_tile_rows) - 1;
                        return static_cast<index_t>(
                            min<int64_t>(static_cast<int64_t>(max_seqlen_k), span));
                    }
                }
                return max_seqlen_k;
            }();
            const index_t eff_kv_tiles =
                ck_tile::integer_divide_ceil(max(eff_kv_len, index_t{0}), FmhaPipeline::kN0);
            if(base_wgs > 0 && prefix >= 4096)
            {
                if(base_wgs < cus && eff_kv_tiles >= 24)
                {
                    index_t s_final = 1;
                    if(eff_kv_tiles >= 128)
                    {
                        const index_t max_s  = min(index_t{16}, eff_kv_tiles / 8);
                        const index_t target = index_t{2} * cus;
                        index_t s_raw        = min(
                            max_s, max(index_t{2}, ck_tile::integer_divide_ceil(target, base_wgs)));
                        constexpr index_t kCand[] = {2, 3, 4, 6, 8, 12, 16};
                        for(index_t cand : kCand)
                        {
                            if(cand <= max_s && base_wgs * cand >= cus &&
                               ((base_wgs * cand) % cus) == 0)
                            {
                                s_raw = cand;
                                if(base_wgs * cand >= target)
                                    break;
                            }
                        }
                        s_final = s_raw;
                    }
                    else
                    {
                        const index_t max_s       = min(index_t{12}, eff_kv_tiles / 5);
                        const index_t target      = (base_wgs * 2 <= cus)
                                                        ? cus
                                                        : min(index_t{3} * base_wgs, index_t{2} * cus);
                        index_t s_raw             = min(max_s, max(index_t{2}, target / base_wgs));
                        constexpr index_t kCand[] = {2, 3, 4, 6, 8, 12};
                        for(index_t cand : kCand)
                        {
                            if(cand <= max_s && base_wgs * cand >= target &&
                               ((base_wgs * cand) % cus) == 0)
                            {
                                s_raw = cand;
                                break;
                            }
                        }
                        s_final = s_raw;
                    }
                    if(s_final >= 2)
                    {
                        plan.kind        = 1;
                        plan.num_splits  = s_final;
                        plan.chunk_outer = true;
                        return plan;
                    }
                }
                else if(!is_swa && base_wgs >= cus && base_wgs < index_t{2} * cus &&
                        eff_kv_tiles >= 64)
                {
                    const index_t max_s      = min(index_t{3}, eff_kv_tiles / 16);
                    const index_t slots_occ4 = index_t{4} * cus;
                    for(index_t cand : {index_t{2}, index_t{3}})
                    {
                        if(cand <= max_s && (((base_wgs * cand) % slots_occ4) == 0 ||
                                             ((base_wgs * cand) % (index_t{2} * cus)) == 0))
                        {
                            plan.kind        = 1;
                            plan.num_splits  = cand;
                            plan.chunk_outer = true;
                            return plan;
                        }
                    }
                }
                else if(is_swa && base_wgs >= cus && base_wgs < index_t{2} * cus &&
                        eff_kv_tiles >= 24)
                {
                    const index_t max_s      = min(index_t{3}, eff_kv_tiles / 10);
                    const index_t slots_occ4 = index_t{4} * cus;
                    if(max_s >= 3 && ((base_wgs * 3) % slots_occ4) == 0)
                    {
                        plan.kind        = 1;
                        plan.num_splits  = 3;
                        plan.chunk_outer = true;
                        return plan;
                    }
                }
            }
            return plan;
        }

        // 1. Small-Grid Full Split (base_wgs < cus, prefix >= 4096, kv_tiles >= 16)
        if(base_wgs > 0 && base_wgs < cus && prefix >= 4096 && kv_tiles >= 16)
        {
            const index_t target_wgs = (base_wgs * 2 <= cus && kv_tiles < 256) ? cus : (2 * cus);
            const index_t s_grid     = target_wgs / base_wgs;
            const index_t s_kv       = kv_tiles / 6;
            const index_t s_raw      = min(s_grid, min(index_t{24}, s_kv));
            const index_t tiles_sp = ck_tile::integer_divide_ceil(kv_tiles, max(s_raw, index_t{1}));
            const index_t s_final =
                (s_raw >= 2) ? ck_tile::integer_divide_ceil(kv_tiles, tiles_sp) : 1;
            if(s_final >= 2)
            {
                plan.kind        = 1;
                plan.num_splits  = s_final;
                plan.chunk_outer = false;
                return plan;
            }
        }

        // 2. Long-KV MALL-Blocked Chunk-Outer Split:
        // On gfx1250 DPX / 96-CU MC partitions, 1 KV head at >= 64K..98K tokens (16..32 MiB)
        // exceeds per-partition MALL/L2 when swept across 1.78..3.56 waves (q=2048/4096).
        // Chunk-outer splitting keeps each chunk <= 6 MiB resident in MALL while smoothing
        // 1.78w / 3.56w WGP wave-tail quantization.
        const bool is_mall_98k = prefix >= 65536 && max_seqlen_k >= 98304 && base_wgs <= 6 * cus &&
                                 (batch * max_seqlen_q) <= 4096 && (kv_tiles / 6) >= 16;
        const bool is_mall_64k_dpx = cus <= 128 && prefix >= 49152 && max_seqlen_k >= 65536 &&
                                     base_wgs > 2 * cus && base_wgs <= 6 * cus &&
                                     (batch * max_seqlen_q) <= 4096 && (kv_tiles / 3) >= 16;
        if(FmhaPipeline::kM0 == 128 && (is_mall_98k || is_mall_64k_dpx))
        {
            const index_t target_s = is_mall_98k ? index_t{6} : index_t{3};
            const index_t tiles_sp = ck_tile::integer_divide_ceil(kv_tiles, target_s);
            plan.kind              = 1;
            plan.num_splits        = ck_tile::integer_divide_ceil(kv_tiles, tiles_sp);
            plan.chunk_outer       = true;
            return plan;
        }

        // 3. True WGP-Resident Occ=3 2D Wave-Tail Split:
        // On gfx1250, 2 CUs form 1 WGP (4 SIMD32s); 1 WG (4 wave32s) occupies 1 wave/SIMD across
        // 1 WGP, so M128 Online Softmax (Occ=3 = 3 waves/SIMD) runs `slots_occ3 = (3 * cus) / 2`
        // concurrent WGs (144 on 96-CU, 384 on 256-CU).
        const index_t slots_occ3 = max((index_t{3} * cus) / index_t{2}, index_t{1});
        const index_t rem_wgs    = base_wgs % slots_occ3;
        if(FmhaPipeline::kM0 == 128 && prefix >= 16384 && base_wgs > slots_occ3 &&
           base_wgs <= 2 * slots_occ3 && rem_wgs > 0 && (rem_wgs * 2 <= slots_occ3) &&
           (rem_wgs % wgs_per_q_tile == 0))
        {
            const index_t tail_q_tiles = rem_wgs / wgs_per_q_tile;
            const index_t main_q_tiles = num_m - tail_q_tiles;
            const index_t s_tail_raw   = min(slots_occ3 / rem_wgs, min(index_t{6}, kv_tiles / 8));
            const index_t t_tiles_sp =
                ck_tile::integer_divide_ceil(kv_tiles, max(s_tail_raw, index_t{1}));
            const index_t tail_splits =
                (s_tail_raw >= 2) ? ck_tile::integer_divide_ceil(kv_tiles, t_tiles_sp) : 1;
            if(main_q_tiles > 0 && tail_q_tiles > 0 && tail_splits >= 2)
            {
                plan.kind         = 2;
                plan.num_splits   = tail_splits;
                plan.tail_q_tiles = tail_q_tiles;
                plan.chunk_outer  = (grid_mode == 1);
                return plan;
            }
        }
        return plan;
    }

    CK_TILE_HOST static size_t GetRuntimeSplitWorkspaceBytes(const Kargs& kargs,
                                                             index_t batch,
                                                             index_t max_seqlen_q,
                                                             index_t max_seqlen_k,
                                                             hipStream_t stream = nullptr)
    {
        if constexpr(!(kSupportsRuntimeSplitLaunch && !HasQTileOffset_ && !SplitPartial_))
            return 0;
        const SplitPlan plan =
            ComputeRuntimeSplitPlan(kargs, batch, max_seqlen_q, max_seqlen_k, stream);
        if(plan.kind == 1)
            return ComputeSplitWorkspaceBytes(
                batch, kargs.num_head_q, max_seqlen_q, plan.num_splits);
        if(plan.kind == 2)
        {
            const index_t q_tile_rows = FmhaPipeline::kM0 >> plan.pack_shift;
            const index_t tail_rows   = plan.tail_q_tiles * q_tile_rows;
            return ComputeSplitWorkspaceBytes(batch, kargs.num_head_q, tail_rows, plan.num_splits);
        }
        return 0;
    }

    CK_TILE_HOST static bool ShouldLaunchRuntimeSplit(const Kargs& kargs,
                                                      index_t batch,
                                                      index_t max_seqlen_q,
                                                      index_t max_seqlen_k,
                                                      hipStream_t stream = nullptr)
    {
        if constexpr(!(kSupportsRuntimeSplitLaunch && !HasQTileOffset_ && !SplitPartial_))
            return false;
        else
            return ComputeRuntimeSplitPlan(kargs, batch, max_seqlen_q, max_seqlen_k, stream).kind !=
                   0;
    }

    CK_TILE_HOST static float LaunchRuntimeSplitEntry(const stream_config& s,
                                                      const Kargs& kargs,
                                                      dim3 unsplit_grids,
                                                      index_t batch,
                                                      index_t max_seqlen_q,
                                                      index_t max_seqlen_k,
                                                      void* external_ws_ptr    = nullptr,
                                                      size_t external_ws_bytes = 0)
    {
        if(external_ws_ptr == nullptr && external_ws_bytes > 0)
            throw std::invalid_argument("qr_tdm_page_tile launch contract: o_acc_bytes > 0 "
                                        "requires non-null o_acc_ptr");
        if constexpr(kSupportsRuntimeSplitLaunch && !HasQTileOffset_ && !SplitPartial_)
        {
            // If no caller-owned workspace is supplied while the stream is capturing a HIP Graph,
            // safely capture the unsplit kernel instead of calling hipMalloc on internal workspace.
            if(external_ws_ptr == nullptr && IsStreamCapturing(s.stream_id_))
                return launch_kernel(s, MakeCheckedKernel(kargs, unsplit_grids, s.stream_id_));
            Kargs tagged_kargs = kargs;
            if((static_cast<uint32_t>(tagged_kargs.seqlen_q) & 0xFFFF0000u) != kLaunchTagMagic &&
               static_cast<uint32_t>(tagged_kargs.seqlen_q) != kLaunchTagInvalid)
            {
                (void)GridSize(batch,
                               tagged_kargs.num_head_q,
                               max_seqlen_q,
                               tagged_kargs.hdim_v,
                               max_seqlen_k,
                               tagged_kargs,
                               s.stream_id_);
            }
            const SplitPlan plan = ComputeRuntimeSplitPlan(
                tagged_kargs, batch, max_seqlen_q, max_seqlen_k, s.stream_id_);
            const index_t pack_shift = plan.pack_shift;
            const index_t grid_mode  = plan.grid_mode;

            if(plan.kind == 1)
            {
                return LaunchRuntimeSplit(s,
                                          tagged_kargs,
                                          batch,
                                          max_seqlen_q,
                                          0,
                                          pack_shift,
                                          plan.num_splits,
                                          plan.chunk_outer,
                                          external_ws_ptr,
                                          external_ws_bytes);
            }
            if(plan.kind == 2)
            {
                const index_t q_tile_rows = FmhaPipeline::kM0 >> pack_shift;
                const index_t num_m       = ck_tile::integer_divide_ceil(max_seqlen_q, q_tile_rows);
                const index_t num_n = ck_tile::integer_divide_ceil(kargs.hdim_v, FmhaPipeline::kN1);
                const index_t eff_heads      = kargs.num_head_q >> pack_shift;
                const index_t main_q_tiles   = num_m - plan.tail_q_tiles;
                const index_t ratio          = max(kargs.nhead_ratio_qk, index_t{1});
                const index_t nhead_k        = max(kargs.num_head_q / ratio, index_t{1});
                const index_t sub_per_kv     = max(ratio >> pack_shift, index_t{1});
                const bool use_kv_slice_grid = (grid_mode == kGridModeKvSliceLpt ||
                                                grid_mode == kGridModeKvSliceLptSnake256Cu);
                const dim3 main_grids =
                    use_kv_slice_grid ? dim3(sub_per_kv * main_q_tiles * num_n, nhead_k, batch)
                                      : dim3(eff_heads, batch, main_q_tiles * num_n);
                if(grid_mode == kGridModeGroupWgpL2)
                    tagged_kargs.seqlen_q =
                        static_cast<index_t>(kLaunchTagMagic | static_cast<uint32_t>(pack_shift));
                const index_t tail_rows = plan.tail_q_tiles * q_tile_rows;
                using MainOffsetKernel  = FmhaBatchPrefillQrTdmPageTileKernel<FmhaPipeline_,
                                                                              EpiloguePipeline_,
                                                                              KvSplits_,
                                                                              QueryTailRows_,
                                                                              true,
                                                                              false,
                                                                              QPrescaled_,
                                                                              GuardedMax_>;
                typename MainOffsetKernel::Kargs main_kargs{tagged_kargs, plan.tail_q_tiles};
                const auto main_kernel =
                    MainOffsetKernel::MakeCheckedKernel(main_kargs, main_grids, s.stream_id_);
                if(ShouldUseMergeRows2(s.stream_id_, batch, tagged_kargs.num_head_q, tail_rows))
                {
                    auto prepared = PrepareRuntimeSplit<2>(s,
                                                           tagged_kargs,
                                                           batch,
                                                           tail_rows,
                                                           tail_rows,
                                                           pack_shift,
                                                           plan.num_splits,
                                                           plan.chunk_outer,
                                                           external_ws_ptr,
                                                           external_ws_bytes);
                    const float elapsed =
                        launch_kernel(s, main_kernel, prepared.split_kernel, prepared.merge_kernel);
                    prepared.ws_lease.Release();
                    return elapsed;
                }
                auto prepared = PrepareRuntimeSplit<1>(s,
                                                       tagged_kargs,
                                                       batch,
                                                       tail_rows,
                                                       tail_rows,
                                                       pack_shift,
                                                       plan.num_splits,
                                                       plan.chunk_outer,
                                                       external_ws_ptr,
                                                       external_ws_bytes);
                const float elapsed =
                    launch_kernel(s, main_kernel, prepared.split_kernel, prepared.merge_kernel);
                prepared.ws_lease.Release();
                return elapsed;
            }
        }
        return -1.0f;
    }

    CK_TILE_HOST static float LaunchRuntimeSplitEntry(const stream_config& s,
                                                      const Kargs& kargs,
                                                      index_t batch,
                                                      index_t max_seqlen_q,
                                                      index_t max_seqlen_k,
                                                      void* external_ws_ptr    = nullptr,
                                                      size_t external_ws_bytes = 0)
    {
        Kargs tmp_kargs       = kargs;
        const dim3 base_grids = GridSize(batch,
                                         kargs.num_head_q,
                                         max_seqlen_q,
                                         kargs.hdim_v,
                                         max_seqlen_k,
                                         tmp_kargs,
                                         s.stream_id_);
        return LaunchRuntimeSplitEntry(s,
                                       tmp_kargs,
                                       base_grids,
                                       batch,
                                       max_seqlen_q,
                                       max_seqlen_k,
                                       external_ws_ptr,
                                       external_ws_bytes);
    }

    CK_TILE_DEVICE void operator()(Kargs kargs) const
    {
#if defined(__HIP_DEVICE_COMPILE__) && !(defined(__gfx1250__) && !defined(__gfx1250_strict__))
        ignore = kargs;
        __builtin_trap();
#else
        // Arena at offset 0 (16-byte-aligned sub-buffers), then the pending metadata slot and
        // per-wave private flush scratch.
        alignas(kLdsBaseAlignmentBytes) __shared__ char smem_ptr[GetSmemSize()];

        const uint32_t raw_launch_tag =
            static_cast<uint32_t>(amd_wave_read_first_lane(kargs.seqlen_q));
        const bool has_launch_tag = (raw_launch_tag & 0xFFFF0000u) == kLaunchTagMagic;
        const index_t grid_mode   = amd_wave_read_first_lane(
            has_launch_tag ? static_cast<index_t>((raw_launch_tag >> 8u) & kLaunchTagGridModeMask) : 0);
        const index_t pack_shift = amd_wave_read_first_lane(
            has_launch_tag ? static_cast<index_t>(raw_launch_tag & 0xFFu) : 0);
        const auto [i_tile_m_raw, i_tile_n, i_head_group, i_split_batch] =
            GetPageTileIndex(kargs, grid_mode, pack_shift);
        const index_t q_tile_off = [&]() -> index_t {
            if constexpr(KvSplits_ == 1 && !SplitPartial_ && HasQTileOffset_)
                return amd_wave_read_first_lane(kargs.q_tile_offset);
            else
                return 0;
        }();
        const index_t i_tile_m  = i_tile_m_raw + q_tile_off;
        const index_t i_nhead   = amd_wave_read_first_lane(i_head_group << pack_shift);
        const index_t rt_splits = [&]() -> index_t {
            if constexpr(SplitPartial_)
                return amd_wave_read_first_lane(kargs.num_splits);
            else
                return KvSplits_;
        }();
        const index_t i_batch  = (!SplitPartial_ && KvSplits_ == 1)
                                     ? i_split_batch
                                     : amd_wave_read_first_lane(i_split_batch / rt_splits);
        const index_t split_id = (!SplitPartial_ && KvSplits_ == 1)
                                     ? 0
                                     : amd_wave_read_first_lane(i_split_batch % rt_splits);
        const index_t i_m0 = amd_wave_read_first_lane(i_tile_m * (FmhaPipeline::kM0 >> pack_shift));
        const index_t i_n1 = amd_wave_read_first_lane(i_tile_n * FmhaPipeline::kN1);

        using Problem = typename FmhaPipeline::Problem;
        constexpr bool kPrefetchPrologueMeta =
            Policy::template UsePrefetchedPrologueMetadata<Problem>();
        long_index_t query_start    = kargs.seqstart_q_ptr[i_batch];
        int32_t prefetched_kv_meta0 = 0;
        int32_t prefetched_kv_meta1 = 0;
        if constexpr(kPrefetchPrologueMeta)
        {
            long_index_t query_end = kargs.seqstart_q_ptr[i_batch + 1];
            if constexpr(kSglangTable)
            {
                prefetched_kv_meta0 = kargs.page_table.kv_indptr[i_batch];
                prefetched_kv_meta1 = kargs.page_table.kv_indptr[i_batch + 1];
            }
            else
            {
                prefetched_kv_meta0 = kargs.page_table.seqlen_k_ptr[i_batch];
            }
            Policy::PinPrologueMetadata(
                query_start, query_end, prefetched_kv_meta0, prefetched_kv_meta1);
            kargs.seqlen_q = query_end - query_start;
        }
        else
        {
            kargs.seqlen_q = kargs.seqstart_q_ptr[i_batch + 1] - query_start;
        }
        if constexpr(QueryTailRows_ > 0)
        {
            const index_t tail_begin = static_cast<index_t>(static_cast<uint32_t>(kargs.seqlen_q) /
                                                            QueryTailRows_ * QueryTailRows_);
            query_start += tail_begin;
            kargs.seqlen_q -= tail_begin;
        }
        if(kargs.seqlen_q <= i_m0)
            return;

        // This sequence's page ids (page_row) and, for the SGLang list, how many it has.
        const int32_t* page_row = nullptr;
        index_t sglang_pages    = 0;
        if constexpr(kSglangTable)
        {
            // kv_page_indices[kv_indptr[b], kv_indptr[b + 1]) are the pages of sequence b; its last
            // page holds kv_last_page_lens[b] tokens.
            const int32_t page_start =
                !kPrefetchPrologueMeta ? kargs.page_table.kv_indptr[i_batch] : prefetched_kv_meta0;
            sglang_pages = (!kPrefetchPrologueMeta ? kargs.page_table.kv_indptr[i_batch + 1]
                                                   : prefetched_kv_meta1) -
                           page_start;
            kargs.seqlen_k = 0;
            if(sglang_pages > 0)
            {
                const int32_t last_page_len = kargs.page_table.kv_last_page_lens[i_batch];
                kargs.seqlen_k = (sglang_pages - 1) * FmhaPipeline::kPageBlockSize + last_page_len;
            }
            page_row = kargs.page_table.kv_page_indices + page_start;
        }
        else if constexpr(!kPrefetchPrologueMeta)
        {
            kargs.seqlen_k = kargs.page_table.seqlen_k_ptr[i_batch];
        }
        else
        {
            kargs.seqlen_k = prefetched_kv_meta0;
        }
        const long_index_t kv_head = i_nhead / kargs.nhead_ratio_qk;
        if constexpr(!kSglangTable)
        {
            const long_index_t first_page =
                static_cast<long_index_t>(i_batch) * kargs.page_table.batch_stride_block_table;
            page_row = kargs.page_table.block_table_ptr + first_page;
        }
        if constexpr(KvSplits_ == 2)
        {
            static_assert(!kSglangTable);
            // Table entries of this sequence's row.
            const index_t page_capacity      = kargs.page_table.batch_stride_block_table;
            const long_index_t orig_seqlen_k = kargs.seqlen_k;
            // N0-aligned split starts preserve all original shuffled physical page IDs.
            const long_index_t span =
                ((static_cast<long_index_t>(kargs.seqlen_k) + 2 * FmhaPipeline::kN0 - 1) /
                 (2 * FmhaPipeline::kN0)) *
                FmhaPipeline::kN0;
            const long_index_t begin   = split_id * span;
            const index_t split_length = static_cast<index_t>(
                max(long_index_t{0}, min(span, static_cast<long_index_t>(kargs.seqlen_k) - begin)));
            // An empty second split of a short KV can start beyond the table (pages smaller than
            // the N0 tile): use its one-past cursor only.
            const index_t raw_skip_pages = begin / FmhaPipeline::kPageBlockSize;
            const index_t skip_pages =
                split_length == 0 ? min(raw_skip_pages, page_capacity) : raw_skip_pages;
            kargs.seqlen_k = split_length;
            if constexpr(FmhaMask::IsMasking)
            {
                // The split sees KV [begin, begin + seqlen_k) of the original keys: shift the
                // window so that the mask stays in the original coordinates (bottom-right only).
                const index_t shift = static_cast<index_t>(orig_seqlen_k - begin - kargs.seqlen_k);
                if(kargs.window_size_right >= 0)
                    kargs.window_size_right += shift;
                if(kargs.window_size_left >= 0)
                    kargs.window_size_left -= shift;
            }
            page_row += skip_pages;
        }
        if constexpr(SplitPartial_ && !kUseAsmD64M128N64)
        {
            static_assert(!kSglangTable);
            const index_t page_capacity      = kargs.page_table.batch_stride_block_table;
            const long_index_t orig_seqlen_k = kargs.seqlen_k;
            long_index_t eff_seqlen_k        = orig_seqlen_k;
            if constexpr(FmhaMask::IsMasking)
            {
                if(kargs.mask_type != GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT &&
                   kargs.mask_type != GenericAttentionMaskEnum::NO_MASK &&
                   kargs.window_size_right >= 0)
                {
                    const index_t row_bound =
                        kargs.q_row_limit > 0 ? min(kargs.seqlen_q, kargs.q_row_limit) : kargs.seqlen_q;
                    const index_t wg_q_end =
                        kUseAsmD64M256N64
                            ? min(row_bound, i_m0 + (FmhaPipeline::kM0 >> pack_shift))
                            : row_bound;
                    if(wg_q_end < kargs.seqlen_q)
                    {
                        const long_index_t max_k =
                            (orig_seqlen_k - static_cast<long_index_t>(kargs.seqlen_q)) +
                            static_cast<long_index_t>(wg_q_end) +
                            static_cast<long_index_t>(kargs.window_size_right);
                        eff_seqlen_k = min(orig_seqlen_k, max(long_index_t{0}, max_k));
                    }
                }
            }
            const long_index_t step_k =
                max(static_cast<long_index_t>(FmhaPipeline::kN0),
                    static_cast<long_index_t>(FmhaPipeline::kPageBlockSize));
            const long_index_t total_steps  = (eff_seqlen_k + step_k - 1) / step_k;
            const long_index_t steps_per_sp = (total_steps + rt_splits - 1) / rt_splits;
            const long_index_t span         = steps_per_sp * step_k;
            const long_index_t begin        = static_cast<long_index_t>(split_id) * span;
            const index_t split_length =
                static_cast<index_t>(max(long_index_t{0}, min(span, eff_seqlen_k - begin)));
            const index_t raw_skip_pages =
                static_cast<index_t>(begin / FmhaPipeline::kPageBlockSize);
            const index_t skip_pages =
                split_length == 0 ? min(raw_skip_pages, page_capacity) : raw_skip_pages;
            kargs.seqlen_k = split_length;
            if constexpr(FmhaMask::IsMasking)
            {
                const index_t shift = static_cast<index_t>(orig_seqlen_k - begin - kargs.seqlen_k);
                if(kargs.window_size_right >= 0)
                    kargs.window_size_right += shift;
                if(kargs.window_size_left >= 0)
                    kargs.window_size_left -= shift;
            }
            page_row += skip_pages;
        }
        const auto* q_ptr = reinterpret_cast<const QDataType*>(kargs.q_ptr) +
                            query_start * kargs.stride_q +
                            static_cast<long_index_t>(i_nhead) * kargs.nhead_stride_q;
        const auto* k_ptr =
            reinterpret_cast<const KDataType*>(kargs.k_ptr) + kv_head * kargs.nhead_stride_k;
        const auto* v_ptr =
            reinterpret_cast<const VDataType*>(kargs.v_ptr) + kv_head * kargs.nhead_stride_v;
        auto* o_ptr = reinterpret_cast<ODataType*>(kargs.o_ptr) + query_start * kargs.stride_o +
                      static_cast<long_index_t>(i_nhead) * kargs.nhead_stride_o;
        if constexpr(KvSplits_ == 2)
            o_ptr += static_cast<long_index_t>(split_id) * kargs.split_stride_o;

        if constexpr(kUseAsmD64M256N64)
        {
            const index_t q_tile_rows = FmhaPipeline::kM0 >> pack_shift;
            const index_t row_bound   = [&]() {
                if constexpr(SplitPartial_)
                    return kargs.q_row_limit > 0 ? min(kargs.seqlen_q, kargs.q_row_limit)
                                                   : kargs.seqlen_q;
                else
                    return kargs.seqlen_q;
            }();
            if(i_m0 >= row_bound)
                return;
            const index_t valid_q  = min(row_bound - i_m0, q_tile_rows);
            int32_t left_mask_off  = -0x3FFFFFFF;
            int32_t right_mask_off = 0x3FFFFFFF;
            if constexpr(FmhaMask::IsMasking)
            {
                const bool is_top_left =
                    kargs.mask_type == GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT;
                const int64_t diag = is_top_left ? int64_t{0}
                                                 : (static_cast<int64_t>(kargs.seqlen_k) -
                                                    static_cast<int64_t>(kargs.seqlen_q));
                if(kargs.window_size_left >= 0)
                    left_mask_off = static_cast<int32_t>(
                        clamp<int64_t>(diag - static_cast<int64_t>(kargs.window_size_left),
                                       int64_t{-0x3FFFFFFF},
                                       int64_t{0x3FFFFFFF}));
                if(kargs.window_size_right >= 0)
                    right_mask_off = static_cast<int32_t>(
                        clamp<int64_t>(diag + static_cast<int64_t>(kargs.window_size_right),
                                       int64_t{-0x3FFFFFFF},
                                       int64_t{0x3FFFFFFF}));
            }
            void* o_tile_ptr        = nullptr;
            float* lse_tile_ptr     = nullptr;
            index_t o_row_stride    = kargs.stride_o;
            long_index_t lse_nh_str = kargs.seqlen_q;
            if constexpr(SplitPartial_)
            {
                const long_index_t ws_row0 =
                    static_cast<long_index_t>(i_batch) * kargs.ws_seq_stride + i_m0;
                o_tile_ptr = kargs.partial_o_ptr +
                             static_cast<long_index_t>(split_id) * kargs.split_stride_o +
                             ws_row0 * kargs.stride_o_acc +
                             static_cast<long_index_t>(i_nhead) * kargs.nhead_stride_o_acc;
                lse_tile_ptr = kargs.partial_lse_ptr +
                               static_cast<long_index_t>(split_id) * kargs.split_stride_lse +
                               static_cast<long_index_t>(i_nhead) * kargs.nhead_stride_lse +
                               ws_row0;
                o_row_stride = kargs.stride_o_acc;
                lse_nh_str   = kargs.nhead_stride_lse;
            }
            else
            {
                o_tile_ptr = o_ptr + static_cast<long_index_t>(i_m0) * kargs.stride_o;
            }
            FmhaPipeline::template RunAsmD64M256N64<SplitPartial_, QPrescaled_, GuardedMax_>(
                smem_ptr,
                q_ptr,
                k_ptr,
                v_ptr,
                o_tile_ptr,
                lse_tile_ptr,
                page_row,
                kargs.seqlen_q,
                kargs.seqlen_k,
                i_m0,
                valid_q,
                pack_shift,
                kargs.stride_q,
                kargs.stride_k,
                kargs.stride_v,
                o_row_stride,
                static_cast<long_index_t>(kargs.batch_stride_k),
                static_cast<long_index_t>(kargs.batch_stride_v),
                lse_nh_str,
                left_mask_off,
                right_mask_off,
                kargs.scale_s,
                (has_launch_tag && ((raw_launch_tag & kLaunchTagCluster4) != 0u))
                    ? kCluster4WgMask
                    : uint16_t{0u});
            return;
        }
        else if constexpr(kUseAsmD64M128N64)
        {
            const index_t q_tile_rows = FmhaPipeline::kM0 >> pack_shift;
            const index_t row_bound   = [&]() {
                if constexpr(SplitPartial_)
                    return kargs.q_row_limit > 0 ? min(kargs.seqlen_q, kargs.q_row_limit)
                                                   : kargs.seqlen_q;
                else
                    return kargs.seqlen_q;
            }();
            if(i_m0 >= row_bound)
                return;
            const index_t valid_q   = min(row_bound - i_m0, q_tile_rows);
            const int64_t orig_sk   = static_cast<int64_t>(kargs.seqlen_k);
            const int64_t diag_orig = [&]() {
                if constexpr(FmhaMask::IsMasking)
                {
                    const bool is_top_left =
                        kargs.mask_type == GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT;
                    return is_top_left ? int64_t{0}
                                       : (orig_sk - static_cast<int64_t>(kargs.seqlen_q));
                }
                else
                {
                    return int64_t{0};
                }
            }();
            index_t eff_seqlen_k = kargs.seqlen_k;
            int64_t begin        = 0;
            if constexpr(SplitPartial_)
            {
                static_assert(!kSglangTable);
                int64_t wg_min_k = 0;
                int64_t wg_max_k = orig_sk - 1;
                if constexpr(FmhaMask::IsMasking)
                {
                    if(kargs.window_size_left >= 0)
                    {
                        const int64_t lo = static_cast<int64_t>(i_m0) + diag_orig -
                                           static_cast<int64_t>(kargs.window_size_left);
                        if(lo > wg_min_k)
                            wg_min_k = lo;
                    }
                    if(kargs.window_size_right >= 0)
                    {
                        const int64_t hi = static_cast<int64_t>(i_m0 + valid_q - 1) + diag_orig +
                                           static_cast<int64_t>(kargs.window_size_right);
                        if(hi < wg_max_k)
                            wg_max_k = hi;
                    }
                }
                if(wg_min_k > wg_max_k || orig_sk <= 0)
                {
                    eff_seqlen_k = 0;
                }
                else
                {
                    const index_t wg_first = static_cast<index_t>(wg_min_k >> 6);
                    const index_t wg_last  = static_cast<index_t>(wg_max_k >> 6);
                    const index_t wg_nt    = wg_last - wg_first + 1;
                    const index_t q_sp     = wg_nt / rt_splits;
                    const index_t r_sp     = wg_nt - q_sp * rt_splits;
                    const index_t sp_first =
                        wg_first + split_id * q_sp + (split_id < r_sp ? split_id : r_sp);
                    const index_t sp_nt = q_sp + (split_id < r_sp ? 1 : 0);
                    if(sp_nt <= 0)
                    {
                        eff_seqlen_k = 0;
                    }
                    else
                    {
                        begin                = static_cast<int64_t>(sp_first) << 6;
                        const int64_t sp_end = static_cast<int64_t>(sp_first + sp_nt) << 6;
                        const int64_t cap    = sp_end < orig_sk ? sp_end : orig_sk;
                        eff_seqlen_k = static_cast<index_t>(cap > begin ? (cap - begin) : 0);
                        page_row += sp_first;
                    }
                }
            }

            int32_t left_mask_off  = -0x3FFFFFFF;
            int32_t right_mask_off = 0x3FFFFFFF;
            if constexpr(FmhaMask::IsMasking)
            {
                if(kargs.window_size_left >= 0)
                    left_mask_off = static_cast<int32_t>(clamp<int64_t>(
                        (diag_orig - static_cast<int64_t>(kargs.window_size_left)) - begin,
                        int64_t{-0x3FFFFFFF},
                        int64_t{0x3FFFFFFF}));
                if(kargs.window_size_right >= 0)
                    right_mask_off = static_cast<int32_t>(clamp<int64_t>(
                        (diag_orig + static_cast<int64_t>(kargs.window_size_right)) - begin,
                        int64_t{-0x3FFFFFFF},
                        int64_t{0x3FFFFFFF}));
            }
            void* o_tile_ptr        = nullptr;
            float* lse_tile_ptr     = nullptr;
            index_t o_row_stride    = kargs.stride_o;
            long_index_t lse_nh_str = kargs.seqlen_q;
            if constexpr(SplitPartial_)
            {
                const long_index_t ws_row0 =
                    static_cast<long_index_t>(i_batch) * kargs.ws_seq_stride + i_m0;
                o_tile_ptr = kargs.partial_o_ptr +
                             static_cast<long_index_t>(split_id) * kargs.split_stride_o +
                             ws_row0 * kargs.stride_o_acc +
                             static_cast<long_index_t>(i_nhead) * kargs.nhead_stride_o_acc;
                lse_tile_ptr = kargs.partial_lse_ptr +
                               static_cast<long_index_t>(split_id) * kargs.split_stride_lse +
                               static_cast<long_index_t>(i_nhead) * kargs.nhead_stride_lse +
                               ws_row0;
                o_row_stride = kargs.stride_o_acc;
                lse_nh_str   = kargs.nhead_stride_lse;
            }
            else
            {
                o_tile_ptr = o_ptr + static_cast<long_index_t>(i_m0) * kargs.stride_o;
            }
            FmhaPipeline::template RunAsmD64M128N64<SplitPartial_>(
                smem_ptr,
                q_ptr,
                k_ptr,
                v_ptr,
                o_tile_ptr,
                lse_tile_ptr,
                page_row,
                kargs.seqlen_q,
                eff_seqlen_k,
                i_m0,
                valid_q,
                pack_shift,
                kargs.stride_q,
                kargs.stride_k,
                kargs.stride_v,
                o_row_stride,
                static_cast<long_index_t>(kargs.batch_stride_k),
                static_cast<long_index_t>(kargs.batch_stride_v),
                lse_nh_str,
                left_mask_off,
                right_mask_off,
                kargs.scale_s);
            return;
        }
        else
        {
            using KLengths =
                decltype(make_tuple(number<FmhaPipeline::kN0>{}, number<FmhaPipeline::kK0>{}));
            using VLengths =
                decltype(make_tuple(number<FmhaPipeline::kN1>{}, number<FmhaPipeline::kK1>{}));
            const auto k_window = FmhaBatchPrefillQrTdmPageTileWindow < KDataType, KLengths, void,
                       FmhaPipeline::kAlignmentK, FmhaPipeline::kPageBlockSize,
                       FmhaPipeline::kQKHeaddim, FmhaPipeline::kVectorSize, kKWindowKind,
                       Policy::Options::kScalarRowClamp, Policy::kDrainLdsBeforeTdmIssue,
                       (FmhaPipeline::Geometry::kWaves > 4) && !kIsM256ThreeSlot, kIsM256ThreeSlot,
                       FmhaPipeline::kN0 > {k_ptr,
                                            kargs.seqlen_k,
                                            kargs.stride_k,
                                            page_row,
                                            static_cast<long_index_t>(kargs.batch_stride_k),
                                            {},
                                            {0, 0}};
            const auto v_window = FmhaBatchPrefillQrTdmPageTileWindow < VDataType, VLengths, void,
                       FmhaPipeline::kAlignmentV, FmhaPipeline::kPageBlockSize, FmhaPipeline::kN1,
                       FmhaPipeline::kVectorSize, kVWindowKind, Policy::Options::kScalarRowClamp,
                       Policy::kDrainLdsBeforeTdmIssue,
                       (FmhaPipeline::Geometry::kWaves > 4) && !kIsM256ThreeSlot, kIsM256ThreeSlot,
                       FmhaPipeline::kN0 > {v_ptr,
                                            kargs.seqlen_k,
                                            kargs.stride_v,
                                            page_row,
                                            static_cast<long_index_t>(kargs.batch_stride_v),
                                            {},
                                            {0, 0}};

            // FmhaFwdMaskKargs is only part of Kargs when the problem actually masks.
            // A dense instance therefore must not read the window from Kargs, exactly as
            // the generic batch-prefill kernel guards this with kHasMask.
            const FmhaMask mask = [&]() {
                if constexpr(FmhaMask::IsMasking)
                {
                    if constexpr(kHasSink)
                        return make_generic_attention_mask_from_lr_window<FmhaMask>(
                            kargs.window_size_left,
                            kargs.window_size_right,
                            kargs.sink_size,
                            kargs.seqlen_q,
                            kargs.seqlen_k,
                            kargs.mask_type == GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT);
                    else
                        return make_generic_attention_mask_from_lr_window<FmhaMask>(
                            kargs.window_size_left,
                            kargs.window_size_right,
                            kargs.seqlen_q,
                            kargs.seqlen_k,
                            kargs.mask_type == GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT);
                }
                else
                {
                    return FmhaMask{kargs.seqlen_q, kargs.seqlen_k};
                }
            }();

            // Per-head sink logit in the score domain, as in the existing batch prefill kernel.
            // With bias the core seeds the row max with sink_v * log2(e), so the logit enters as
            // is.
            const float sink_value = [&]() {
                if constexpr(kHasSink && BiasEnum != BlockAttentionBiasEnum::NO_BIAS)
                    return kargs.sink_ptr != nullptr
                               ? *(static_cast<const float*>(kargs.sink_ptr) + i_nhead)
                               : -numeric<float>::infinity();
                else if constexpr(kHasSink)
                    return kargs.sink_ptr != nullptr
                               ? *(static_cast<const float*>(kargs.sink_ptr) + i_nhead) /
                                     kargs.scale_s
                               : -numeric<float>::infinity();
                else
                    return -numeric<float>::infinity();
            }();
            // ALiBi with the slope folded into the exp2 domain, as in the existing kernel.
            const auto position_encoding = [&]() {
                if constexpr(BiasEnum == BlockAttentionBiasEnum::ALIBI)
                {
                    const SaccDataType slope =
                        *(reinterpret_cast<const SaccDataType*>(kargs.alibi_slope_ptr) +
                          i_batch * kargs.alibi_slope_stride + i_nhead) *
                        log2e_v<SaccDataType>;
                    if constexpr(FmhaMask::IsMasking)
                        return make_alibi_from_lr_mask<SaccDataType, true>(slope,
                                                                           kargs.window_size_left,
                                                                           kargs.window_size_right,
                                                                           kargs.seqlen_q,
                                                                           kargs.seqlen_k,
                                                                           kargs.mask_type);
                    else
                        return Alibi<SaccDataType, true>{
                            slope, kargs.seqlen_q, kargs.seqlen_k, AlibiMode::FROM_BOTTOM_RIGHT};
                }
                else
                {
                    return EmptyPositionEncoding<SaccDataType>{};
                }
            }();
            const float logits_soft_cap = [&]() {
                if constexpr(kHasLogitsSoftCap)
                    return kargs.logits_soft_cap;
                else
                    return 0.f;
            }();
            // Per-tensor descales, one fp32 each (CheckLaunch requires the pointers): q_descale *
            // k_descale scale the scores with scale_s.
            if constexpr(kPerTensorDescales)
                kargs.scale_s *= *reinterpret_cast<const float*>(kargs.q_descale_ptr) *
                                 *reinterpret_cast<const float*>(kargs.k_descale_ptr);
            const auto q_window = FmhaPageTileQDramWindow<QDataType,
                                                          FmhaPipeline::kM0,
                                                          FmhaPipeline::kSubQKHeaddim,
                                                          FmhaPipeline::Geometry::kWaves>{
                q_ptr, kargs.seqlen_q, kargs.stride_q, kargs.nhead_stride_q, i_m0, pack_shift};

            // Elementwise bias [nhead, total_q, stride_bias], bounded by seqlen_q x seqlen_k.
            auto bias_window = [&]() {
                constexpr auto bias_lengths =
                    make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kN0>{});
                if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS)
                {
                    const BiasDataType* bias_ptr =
                        reinterpret_cast<const BiasDataType*>(kargs.bias_ptr) +
                        static_cast<long_index_t>(i_nhead) * kargs.nhead_stride_bias +
                        query_start * kargs.stride_bias;
                    const auto bias_naive = make_naive_tensor_view<address_space_enum::global>(
                        bias_ptr,
                        make_tuple(kargs.seqlen_q, kargs.seqlen_k),
                        make_tuple(kargs.stride_bias, 1),
                        number<FmhaPipeline::kAlignmentBias>{},
                        number<1>{});
                    const auto bias_view =
                        pad_tensor_view(bias_naive, bias_lengths, sequence<true, true>{});
                    return make_tile_window(bias_view, bias_lengths, {i_m0, 0});
                }
                else
                {
                    return make_null_tile_window(bias_lengths);
                }
            }();
            // LSE [nhead, total_q] (group mode), one value per query row, bounded by seqlen_q.
            auto lse_window = [&]() {
                constexpr auto lse_lengths = make_tuple(number<FmhaPipeline::kM0>{});
                if constexpr(kStoreLSE)
                {
                    auto* lse_ptr = reinterpret_cast<LSEDataType*>(kargs.lse_ptr) +
                                    static_cast<long_index_t>(i_nhead) * kargs.nhead_stride_lse +
                                    query_start;
                    if constexpr(KvSplits_ == 2)
                        lse_ptr += static_cast<long_index_t>(split_id) * kargs.split_stride_lse;
                    const auto lse_naive = make_naive_tensor_view<address_space_enum::global>(
                        lse_ptr,
                        make_tuple(kargs.seqlen_q),
                        make_tuple(1),
                        number<1>{},
                        number<1>{});
                    const auto lse_view = pad_tensor_view(lse_naive, lse_lengths, sequence<true>{});
                    return make_tile_window(lse_view, lse_lengths, {i_m0});
                }
                else
                {
                    return make_null_tile_window(lse_lengths);
                }
            }();
            [[maybe_unused]] auto split_lse_tile = [&]() {
                if constexpr(SplitPartial_)
                    return FmhaPipeline::MakeLSEBlockTile();
                else
                    return 0;
            }();
            auto o_acc_tile = [&]() {
                if constexpr(detail::fmha_page_tile_has_make_lse_block_tile<FmhaPipeline>::value)
                {
                    const auto lse_tile_ptr = [&]() {
                        if constexpr(SplitPartial_)
                            return &split_lse_tile;
                        else
                            return nullptr;
                    }();
                    return FmhaPipeline{}(q_window,
                                          k_window,
                                          v_window,
                                          bias_window,
                                          lse_window,
                                          mask,
                                          position_encoding,
                                          kargs.scale_s,
                                          sink_value,
                                          logits_soft_cap,
                                          smem_ptr + Policy::GetLdsOffsetK0(),
                                          smem_ptr + Policy::GetLdsOffsetK1(),
                                          smem_ptr + Policy::GetLdsOffsetV0(),
                                          smem_ptr + Policy::GetLdsOffsetV1(),
                                          smem_ptr + Policy::GetLdsOffsetPageMetadata(),
                                          lse_tile_ptr);
                }
                else
                {
                    return FmhaPipeline{}(q_window,
                                          k_window,
                                          v_window,
                                          bias_window,
                                          lse_window,
                                          mask,
                                          position_encoding,
                                          kargs.scale_s,
                                          sink_value,
                                          logits_soft_cap,
                                          smem_ptr + Policy::GetLdsOffsetK0(),
                                          smem_ptr + Policy::GetLdsOffsetK1(),
                                          smem_ptr + Policy::GetLdsOffsetV0(),
                                          smem_ptr + Policy::GetLdsOffsetV1(),
                                          smem_ptr + Policy::GetLdsOffsetPageMetadata());
                }
            }();
            if constexpr(SplitPartial_)
            {
                const index_t pack_mask = (index_t{1} << pack_shift) - 1;
                const index_t row_bound =
                    kargs.q_row_limit > 0 ? min(kargs.seqlen_q, kargs.q_row_limit) : kargs.seqlen_q;
                float* const po_base = kargs.partial_o_ptr +
                                       static_cast<long_index_t>(split_id) * kargs.split_stride_o;
                float* const plse_base =
                    kargs.partial_lse_ptr +
                    static_cast<long_index_t>(split_id) * kargs.split_stride_lse;
                constexpr auto o_spans = decltype(o_acc_tile)::get_distributed_spans();
                sweep_tile_span(o_spans[number<0>{}], [&](auto idx0) {
                    const float row_lse = split_lse_tile[make_tuple(idx0)];
                    sweep_tile_span(o_spans[number<1>{}], [&](auto idx1) {
                        const auto m_n = get_x_indices_from_distributed_indices(
                            o_acc_tile.get_tile_distribution(), make_tuple(idx0, idx1));
                        const index_t q_local = i_m0 + (m_n.at(number<0>{}) >> pack_shift);
                        const index_t col     = i_n1 + m_n.at(number<1>{});
                        if(q_local < row_bound && col < kargs.hdim_v)
                        {
                            const index_t g_idx  = m_n.at(number<0>{}) & pack_mask;
                            const index_t head   = i_nhead + g_idx;
                            const index_t ws_row = i_batch * kargs.ws_seq_stride + q_local;
                            if(col == 0)
                            {
                                plse_base[static_cast<long_index_t>(head) * kargs.nhead_stride_lse +
                                          ws_row] = row_lse;
                            }
                            if(row_lse > -numeric<float>::infinity())
                            {
                                po_base[static_cast<long_index_t>(ws_row) * kargs.stride_o_acc +
                                        static_cast<long_index_t>(head) * kargs.nhead_stride_o_acc +
                                        col] = o_acc_tile[make_tuple(idx0, idx1)];
                            }
                        }
                    });
                });
                return;
            }
            // v_descale scales the output.
            if constexpr(kPerTensorDescales)
            {
                const float v_descale = *reinterpret_cast<const float*>(kargs.v_descale_ptr);
                tile_elementwise_inout([v_descale](auto& x) { x *= v_descale; }, o_acc_tile);
            }

            constexpr bool kUseAsyncLdsOStore =
                KvSplits_ == 1 && std::is_same_v<EpiloguePipeline, DefaultRawOStoreEpilogue> &&
                Policy::template UseAsyncLdsOStore<Problem>();
            const index_t q_tile_rows = FmhaPipeline::kM0 >> pack_shift;
            const index_t pack_g      = index_t{1} << pack_shift;
            if constexpr(kUseAsyncLdsOStore)
            {
                constexpr index_t kAsyncOStoreBytes = 16;
                constexpr index_t kAsyncOStoreVec   = kAsyncOStoreBytes / sizeof(ODataType);
                constexpr uint64_t kAsyncOTileSpanLimitBytes = uint64_t{1} << 32;
                auto* o_tile_ptr = o_ptr + static_cast<long_index_t>(i_m0) * kargs.stride_o + i_n1;
                const uint64_t tile_span_bytes = (static_cast<uint64_t>(q_tile_rows - 1) *
                                                      static_cast<uint64_t>(kargs.stride_o) +
                                                  static_cast<uint64_t>(pack_g - 1) *
                                                      static_cast<uint64_t>(kargs.nhead_stride_o) +
                                                  static_cast<uint64_t>(FmhaPipeline::kN1)) *
                                                 sizeof(ODataType);
                const bool nhead_aligned =
                    pack_shift == 0 ||
                    ((kargs.nhead_stride_o >= 0) && (kargs.nhead_stride_o % kAsyncOStoreVec == 0));
                if(__builtin_expect(
                       (reinterpret_cast<uintptr_t>(o_tile_ptr) % kAsyncOStoreBytes == 0) &&
                           (kargs.stride_o >= 0) && (kargs.stride_o % kAsyncOStoreVec == 0) &&
                           nhead_aligned && (tile_span_bytes <= kAsyncOTileSpanLimitBytes),
                       true))
                {
                    const index_t valid_q_rows = min(kargs.seqlen_q - i_m0, q_tile_rows);
                    fmha_tdm_sched_store_o_tile_async_from_lds<FmhaPipeline, kAsyncOStoreBytes>(
                        smem_ptr + Policy::GetLdsOffsetK0(),
                        o_tile_ptr,
                        kargs.stride_o,
                        valid_q_rows << pack_shift,
                        o_acc_tile,
                        kargs.nhead_stride_o,
                        pack_shift);
                    return;
                }
            }

            if constexpr(kCanPackGqaHeads)
            {
                if(pack_shift > 0)
                {
                    const auto o_cast       = cast_tile<ODataType>(o_acc_tile);
                    constexpr auto o_spans  = decltype(o_cast)::get_distributed_spans();
                    const index_t pack_mask = pack_g - 1;
                    sweep_tile_span(o_spans[number<0>{}], [&](auto idx0) {
                        sweep_tile_span(o_spans[number<1>{}], [&](auto idx1) {
                            const auto m_n = get_x_indices_from_distributed_indices(
                                o_cast.get_tile_distribution(), make_tuple(idx0, idx1));
                            const index_t q_row = i_m0 + (m_n.at(number<0>{}) >> pack_shift);
                            const index_t col   = i_n1 + m_n.at(number<1>{});
                            if(q_row < kargs.seqlen_q && col < kargs.hdim_v)
                            {
                                const index_t g_idx = m_n.at(number<0>{}) & pack_mask;
                                o_ptr[static_cast<long_index_t>(q_row) * kargs.stride_o +
                                      static_cast<long_index_t>(g_idx) * kargs.nhead_stride_o +
                                      col]          = o_cast[make_tuple(idx0, idx1)];
                            }
                        });
                    });
                    return;
                }
            }

            const index_t valid_q_rows =
                clamp(kargs.seqlen_q - i_m0, index_t{0}, FmhaPipeline::kM0);
            if(valid_q_rows <= 0)
                return;
            ODataType* o_tile_base = o_ptr + static_cast<long_index_t>(i_m0) * kargs.stride_o;
            const uint64_t epilogue_span_bytes =
                (static_cast<uint64_t>(FmhaPipeline::kM0 - 1) *
                     static_cast<uint64_t>(max(kargs.stride_o, index_t{0})) +
                 static_cast<uint64_t>(max(kargs.hdim_v, index_t{0}))) *
                sizeof(ODataType);
            constexpr uint64_t kBufferSrdMaxBytes = (uint64_t{1} << 31) - 16u;
            if(__builtin_expect(kargs.stride_o >= 0 && epilogue_span_bytes <= kBufferSrdMaxBytes,
                                true))
            {
                auto store_epilogue = [&](auto alignment) {
                    const auto o_naive = make_naive_tensor_view<address_space_enum::global>(
                        o_tile_base,
                        make_tuple(valid_q_rows, kargs.hdim_v),
                        make_tuple(kargs.stride_o, 1),
                        alignment,
                        number<1>{});
                    const auto o_view = pad_tensor_view(
                        o_naive,
                        make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kN1>{}),
                        sequence<true, false>{});
                    auto o_window = make_tile_window(
                        o_view,
                        make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kN1>{}),
                        {0, i_n1});
                    EpiloguePipeline{}(o_window, o_acc_tile, nullptr);
                };
                constexpr index_t kOAlign = FmhaPipeline::kAlignmentO;
                if(kargs.stride_o % kOAlign == 0 &&
                   reinterpret_cast<uintptr_t>(o_tile_base) % (kOAlign * sizeof(ODataType)) == 0)
                    store_epilogue(number<kOAlign>{});
                else
                    store_epilogue(number<1>{});
                return;
            }
            if constexpr(std::is_same_v<EpiloguePipeline, DefaultRawOStoreEpilogue>)
            {
                // Single-tile stride >= 2 GiB fallback: 64-bit global pointer store per element.
                const auto o_cast      = cast_tile<ODataType>(o_acc_tile);
                constexpr auto o_spans = decltype(o_cast)::get_distributed_spans();
                sweep_tile_span(o_spans[number<0>{}], [&](auto idx0) {
                    sweep_tile_span(o_spans[number<1>{}], [&](auto idx1) {
                        const auto m_n = get_x_indices_from_distributed_indices(
                            o_cast.get_tile_distribution(), make_tuple(idx0, idx1));
                        const index_t local_r = m_n.at(number<0>{});
                        const index_t col     = i_n1 + m_n.at(number<1>{});
                        if(local_r < valid_q_rows && col < kargs.hdim_v)
                            o_tile_base[static_cast<long_index_t>(local_r) * kargs.stride_o + col] =
                                o_cast[make_tuple(idx0, idx1)];
                    });
                });
            }
        }
#endif
    }
};

} // namespace ck_tile
