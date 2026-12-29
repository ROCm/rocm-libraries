// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/block/block_attention_kvcache_layout_enum.hpp"

#include <type_traits>

// Set to 1 by every build rule that compiles a page-tile instance with
// -mllvm -amdgpu-expert-scheduling-mode (one of the scheduled-TDM FMHA flags that
// fmha_batch_prefill_qr_tdm_page_tile_kernel.hpp requires). The page tile was validated and
// measured only in that mode, where the compiler places the VALU dependence waits itself
// (WAVE_SCHED_MODE). An -mllvm option is invisible to the preprocessor, so the build states it with
// this define, and both page-tile pipelines refuse to compile without it.
#ifndef CK_TILE_FMHA_PAGE_TILE_EXPERT_SCHEDULING
#define CK_TILE_FMHA_PAGE_TILE_EXPERT_SCHEDULING 0
#endif

// 1 when the build has verified that the compiler protects the WMMA operand WAR of the
// scheduled-TDM hazard note (block_fmha_pipeline_qr_ks_vs_tdm_sched_policy.hpp) itself in expert
// scheduling mode by placing a va_vdst wait before every load that overwrites a source of a WMMA
// still in flight. Verified ROCm clang >= 24 build rules set this define explicitly (checked by an
// automated ISA scan test); uncharacterized builds default conservatively to 0 so the guard's own
// drains and RAW fences stay active unless explicitly opted in.
#ifndef CK_TILE_FMHA_PAGE_TILE_COMPILER_GUARDS_WMMA_OPERANDS
#define CK_TILE_FMHA_PAGE_TILE_COMPILER_GUARDS_WMMA_OPERANDS 0
#endif

namespace ck_tile {

namespace detail {
// Vectorized KV cache problems (batch prefill VECTORIZED_LAYOUT); non-paged problems have no
// kKVMemoryLayout member.
template <typename Problem, typename = void>
struct fmha_tdm_is_vectorized_kv : std::false_type
{
};
template <typename Problem>
struct fmha_tdm_is_vectorized_kv<Problem, std::void_t<decltype(Problem::kKVMemoryLayout)>>
    : bool_constant<Problem::kKVMemoryLayout ==
                    BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT>
{
};
} // namespace detail

// Waits until every asynchronous global-to-LDS load of the wave has completed, marked or not
// (s_wait_asynccnt<0>() lowers to wait_asyncmark when asyncmark builtins are enabled and skips
// unmarked inline-asm DMAs; s_wait_asynccnt_hw<0>() waits on hardware ASYNCcnt directly).
CK_TILE_DEVICE void fmha_page_tile_wait_page_id_dma()
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__)
    s_wait_asynccnt_hw<0>();
    asm volatile("" ::: "memory");
#else
    s_wait_asynccnt<0>();
#endif
}

// Dedicated write-only flush-scratch variant of the gfx1250 LDS Write-Q flush (PLAT-216123 /
// DEGFXARCD-12240): issues the 6-lane ds_or_b32 + s_wait_dscnt 0 sequence using a single low-256
// VGPR (ds_or_b32 v_addr, v_addr) when uniform_scratch_lds_addr points to a wave-private scratch
// dword whose value is never read.
CK_TILE_DEVICE void amd_gfx1250_lds_flush_scratch_direct_copy(uint32_t uniform_scratch_lds_addr)
{
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1250__) || defined(__gfx1250_strict__))
    const uint32_t s_addr = __builtin_amdgcn_readfirstlane(uniform_scratch_lds_addr);
    uint32_t save_exec;
    uint32_t v_addr;
    asm volatile("s_mov_b32 %0, exec_lo\n\t"
                 "s_mov_b32 exec_lo, 0x3f\n\t"
                 "s_wait_alu depctr_sa_sdst(0)\n\t"
                 "v_mov_b32 %1, %2\n\t"
                 "s_wait_alu depctr_va_vdst(0)\n\t"
                 "ds_or_b32 %1, %1\n\t"
                 "s_mov_b32 exec_lo, %0\n\t"
                 "s_wait_alu depctr_sa_sdst(0)\n\t"
                 "s_wait_dscnt 0x0"
                 : "=&s"(save_exec), "=&v"(v_addr)
                 : "s"(s_addr)
                 : "memory");
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__)
    ignore = uniform_scratch_lds_addr;
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
#else
    ignore = uniform_scratch_lds_addr;
#endif
}

// A page-tile barrier that waits for at most lgkmcnt outstanding LDS operations. block_sync_lds
// drops its workgroup LDS fences for a nonzero count, so LDS loads stay in flight across the
// barrier. Fenced keeps the fences (block_sync_lds of every count before that change): the
// release fence drains the LDS loads (s_wait_dscnt 0), so no load result stays live across the
// barrier. Tiles whose register pressure sits at an occupancy limit use it
// (fmha_page_tile_fenced_barriers_v).
template <bool Fenced, index_t lgkmcnt>
CK_TILE_DEVICE void fmha_page_tile_block_sync_lds()
{
    if constexpr(Fenced && lgkmcnt != 0)
    {
        s_waitcnt_lgkm<lgkmcnt>();
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
#if defined(__gfx12__)
        __builtin_amdgcn_s_barrier_signal(-1);
        __builtin_amdgcn_s_barrier_wait(-1);
#else
        __builtin_amdgcn_s_barrier();
#endif
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    }
    else
    {
        block_sync_lds<lgkmcnt>();
    }
}

// s_wait_tensorcnt_barrier with the barrier of fmha_page_tile_block_sync_lds.
template <bool Fenced, index_t tensorcnt, index_t lgkmcnt = waitcnt_arg::kMaxLgkmCnt>
CK_TILE_DEVICE void fmha_page_tile_tensorcnt_barrier()
{
    s_wait_tensorcnt<tensorcnt>();
    fmha_page_tile_block_sync_lds<Fenced, lgkmcnt>();
}

// Baseline software-wait mode for the WMMA operand guard (full drains, RAW fences): true when the
// compiler does not protect the hazard (!CK_TILE_FMHA_PAGE_TILE_COMPILER_GUARDS_WMMA_OPERANDS).
// Specific tile classes (all spilling D128 M128 tiles -- vectorized via GroupedDrain and linear
// via WmmaFirstPlacement RAW fences -- plus linear soft-cap, P16 D64, unmasked linear D64 M128
// at P >= 64 / P != 128, and unmasked linear D64 M64) still retain explicit depctr_va_vdst(0)
// waits under COMPILER_GUARDS_WMMA_OPERANDS == 1 via kFmhaBatchPrefillPageTileGuardWaitsFor.
inline constexpr bool kFmhaBatchPrefillPageTileGuardWaits =
    !CK_TILE_FMHA_PAGE_TILE_COMPILER_GUARDS_WMMA_OPERANDS;

// Independent page-size / tile-size geometry for gfx1250 batch prefill.
//
// The logical KV tile stays N128 (with M128 or M64 query tiles); only the physical KV allocation
// page changes. This header owns the compile-time page geometry, the per-wave
// owned page metadata and the ordinary linear page-local TDM writer. It does
// not own attention computation, and it deliberately has no runtime page switch,
// no gather path and no shuffled-layout branch.

// Fragments one wave issues per K/V tile: one 32-row box for P>=64, two 16-row boxes for P16.
template <index_t PageSize>
inline constexpr index_t kFmhaBatchPrefillPageFragmentsPerWave = PageSize == 16 ? 2 : 1;

// The page-size gate of the page tile: the pipeline, its wrapper and the kernel instantiate these
// traits. Supported pages satisfy P % N == 0 or N % P == 0 (N = 128): P256/P1024 slice one page,
// P128 maps one page to one tile, P64 two pages to one tile, P16 bundles eight independently
// mapped fragments.
template <index_t PageSize, index_t HeadDim, index_t NumScratchWaves = 4, index_t TileRows = 128>
struct FmhaBatchPrefillPageTileTraits
{
    static_assert(PageSize == 16 || PageSize == 64 || PageSize == 128 || PageSize == 256 ||
                      PageSize == 1024,
                  "page size must be 16, 64, 128, 256 or 1024");
    static_assert(HeadDim == 64 || HeadDim == 128, "head dim must be 64 or 128");
    static_assert(NumScratchWaves == 4 || (PageSize >= 64 && NumScratchWaves == 8),
                  "scratch wave count must be 4 (or 8 on P>=64 M256)");
    static_assert(TileRows == 128 ||
                      (TileRows == 64 && PageSize >= 64 && HeadDim == 64 && NumScratchWaves == 4),
                  "tile rows must be 128 (or 64 on 4-wave D64 P>=64)");

    static constexpr index_t kTileRows         = TileRows;
    static constexpr index_t kWaves            = 4;
    static constexpr index_t kRowsPerWave      = kTileRows / kWaves;
    static constexpr index_t kFragmentsPerWave = kFmhaBatchPrefillPageFragmentsPerWave<PageSize>;
    static constexpr index_t kFragmentRows     = PageSize == 16 ? 16 : kRowsPerWave;
    static constexpr index_t kMetadataBytes    = PageSize == 16 ? 32 : 16;
    // One private 4-byte LDS Write-Q flush scratch dword per wave, placed immediately after the
    // pending page-id metadata slot and disjoint from every active TDM/DMA buffer (PLAT-216123).
    static constexpr index_t kFlushScratchBytes =
        NumScratchWaves * static_cast<index_t>(sizeof(uint32_t));
    static constexpr index_t kSidebandLdsBytes = kMetadataBytes + kFlushScratchBytes;
    // Native tensor issues per wave left in flight after a K/V load group returns.
    // P16 retires fragment 0 (s_wait_tensorcnt<0>() + s_wait_dscnt<0>() + block_sync_lds<0>())
    // before issuing fragment 1, so each K/V load group returns with 1 descriptor in flight for
    // that operand (P>=64 has kFragmentsPerWave == 1 and can overlap up to 3 loads such as
    // Q + K0 + V0 or K0 + V0 + K1 in kEarlyKvPrologue, which P16 never enters).
    static constexpr index_t kKPrefetchTensorCount = 1;
    static constexpr index_t kVPrefetchTensorCount = 1;

    static_assert(PageSize % TileRows == 0 || TileRows % PageSize == 0,
                  "supported pages satisfy P % N == 0 or N % P == 0");
    static_assert(kWaves * kRowsPerWave == kTileRows);
    static_assert(kFragmentsPerWave * kFragmentRows == kRowsPerWave);
};

// KV tile order of a query tile with sink tokens (StreamingLLM): the loop first visits the sink
// tiles from origin 0 and then jumps to the window start, so tile i starts at 128*i below
// sink_tiles and at resume_origin + 128*(i - sink_tiles) from there. Without sink tokens the
// tiles are contiguous from the first origin.
struct FmhaPageTileSinkTiles
{
    index_t sink_tiles;
    index_t resume_origin;
};

// One owned fragment's page metadata.
struct FmhaBatchPrefillPageFragmentId
{
    index_t physical_page = 0;
    index_t valid_rows    = 0;
};

// Wave-local owned metadata.
//   P>=128: owned[0] carries the one shared physical id and the logical tile's
//           valid rows (0..128).
//   P64   : owned[0] carries the id of the page holding this wave's 32-row slice (waves 0-1
//           the tile's first page, waves 2-3 its second) and the logical tile's valid rows.
//   P16   : owned[r] is fragment f = 2*w + r with valid_rows 0..16.
template <index_t PageSize>
struct FmhaBatchPrefillPageTileIds
{
    static constexpr index_t kFragmentsPerWave = kFmhaBatchPrefillPageFragmentsPerWave<PageSize>;

    array<FmhaBatchPrefillPageFragmentId, kFragmentsPerWave> owned{};
};

namespace detail {

// Per-wave page source distribution (P16 16-row fragments, P64 32-row slices). One warp
// coordinate factor of length 1 keeps the ordinary source coordinate (0,0) in all four waves:
// each wave rebases its own physical page pointer, so no 32*w or 16*w source offset may enter
// the view.
template <index_t Rows, index_t BoxWidth>
CK_TILE_HOST_DEVICE constexpr auto MakePageFragmentDistribution()
{
    return make_static_tile_distribution(
        tile_distribution_encoding<sequence<>,
                                   tuple<sequence<1, Rows>, sequence<BoxWidth>>,
                                   tuple<sequence<1>>,
                                   tuple<sequence<0>>,
                                   sequence<1, 2>,
                                   sequence<1, 0>>{},
        bool_constant<true>{});
}

// P >= TileRows keeps the four-wave kRowsPerWave split (one page base for the whole tile).
template <index_t BoxWidth, index_t RowsPerWave = 32>
CK_TILE_HOST_DEVICE constexpr auto MakePageN32RowDistribution()
{
    return make_static_tile_distribution(
        tile_distribution_encoding<sequence<>,
                                   tuple<sequence<4, RowsPerWave>, sequence<BoxWidth>>,
                                   tuple<sequence<1>>,
                                   tuple<sequence<0>>,
                                   sequence<1, 2>,
                                   sequence<1, 0>>{},
        bool_constant<true>{});
}

// Box width of the LDS write view fixes the operand: K is D+8, V is D.
template <typename LdsWindow, index_t HeadDim>
CK_TILE_HOST_DEVICE constexpr index_t CheckBoxWidth()
{
    using LdsLengths            = typename remove_cvref_t<LdsWindow>::WindowLengths;
    constexpr index_t kBoxWidth = LdsLengths{}.at(number<1>{});
    static_assert(kBoxWidth == HeadDim + 8 || kBoxWidth == HeadDim,
                  "page tile writer accepts the K (D+8) or V (D) LDS write view only");
    return kBoxWidth;
}

} // namespace detail

// Ordinary page-local writer. It issues the fixed number of first-class rank-2
// TDM boxes the schedule expects (also for absent fragments, which read no global
// row and rely on the descriptor's out-of-bounds fill) and leaves inserted V
// padding bytes untouched.
template <index_t PageSize, index_t HeadDim, index_t TileRows = 128>
struct FmhaBatchPrefillLinearPageTileWriter
{
    using Traits = FmhaBatchPrefillPageTileTraits<PageSize, HeadDim, 4, TileRows>;

    static_assert(Traits::kTileRows == 128 || Traits::kTileRows == 64);
    static_assert(Traits::kWaves == 4);
    static_assert(Traits::kMetadataBytes % 16 == 0, "pending metadata slot alignment contract");

    static constexpr index_t kWaves            = Traits::kWaves;
    static constexpr index_t kRowsPerWave      = Traits::kRowsPerWave;
    static constexpr index_t kFragmentsPerWave = Traits::kFragmentsPerWave;
    static constexpr index_t kFragmentRows     = Traits::kFragmentRows;
    static constexpr index_t kPageSize         = PageSize;
    static constexpr index_t kHeadDim          = HeadDim;
    // Pages smaller than the tile: every wave rebases its own page (P16 per fragment, P64 per
    // 32-row slice). Whole-tile pages share one base and the four-wave split.
    static constexpr bool kPerWavePage = PageSize < Traits::kTileRows;

    // This wave's owned fragment valid rows, in physical page coordinates.
    CK_TILE_HOST_DEVICE static constexpr index_t fragment_valid_rows(
        index_t wave, index_t fragment, const FmhaBatchPrefillPageTileIds<PageSize>& ids)
    {
        if constexpr(PageSize == 16)
        {
            (void)wave;
            return clamp(ids.owned[fragment].valid_rows, index_t{0}, index_t{kFragmentRows});
        }
        else
        {
            (void)fragment;
            return clamp(
                ids.owned[0].valid_rows - kRowsPerWave * wave, index_t{0}, index_t{kRowsPerWave});
        }
    }

    // Destination row inside the logical 128-row K/V LDS tile.
    CK_TILE_HOST_DEVICE static constexpr index_t fragment_destination_row(index_t wave,
                                                                          index_t fragment)
    {
        return kRowsPerWave * wave + kFragmentRows * fragment;
    }

    // WORKGROUP COLLECTIVE: for P16 it contains a workgroup barrier between fragments,
    // so every wave of the workgroup must call it the same number of times, from
    // wave-uniform control flow. Callers assert kWaves against their own geometry
    // (pipeline core) and the kernel pins the block to kWaves wave32 waves, so the
    // early return for wave >= kWaves below is unreachable in supported launches.
    // Requires the gfx125 TDM feature; on any other device target the TDM builtins
    // compile to nothing, so instantiating it there is an error.
    template <typename T,
              index_t Alignment,
              typename TDMConfig,
              typename LdsWindow,
              bool RematerializeStride,
              bool DrainLdsBeforeIssue = false>
    CK_TILE_DEVICE static void Load(const T* pool_head_ptr,
                                    long_index_t page_stride,
                                    index_t token_stride,
                                    index_t logical_tile_origin,
                                    const FmhaBatchPrefillPageTileIds<PageSize>& ids,
                                    const TDMConfig& config,
                                    LdsWindow&& lds_window,
                                    number<Alignment>,
                                    bool_constant<RematerializeStride>,
                                    bool_constant<DrainLdsBeforeIssue> = {})
    {
        static_assert(std::is_same_v<remove_cvref_t<T>, bf16_t> ||
                          std::is_same_v<remove_cvref_t<T>, half_t> ||
                          std::is_same_v<remove_cvref_t<T>, fp8_t>,
                      "the page tile writer instantiates BF16, FP16 and FP8");
        static_assert(Alignment > 0 && 64 % Alignment == 0, "unsupported global alignment");
        static_assert(sizeof(T) == 1 || sizeof(T) == 2, "8-bit or 16-bit element size contract");
#if defined(__HIP_DEVICE_COMPILE__)
        static_assert(CK_TILE_ENABLE_TDM_FEATURE,
                      "the page tile writer requires the gfx125 tensor data mover");
#endif

        constexpr index_t kBoxWidth = detail::CheckBoxWidth<LdsWindow, HeadDim>();

        const index_t wave = get_warp_id();
        if(wave >= kWaves)
            return;

        const auto lds_view   = lds_window.get_bottom_tensor_view();
        const auto lds_origin = lds_window.get_window_origin();

        // Within-page token offset of this wave's slice: the tile's offset in its page for
        // P>=TileRows, the slice's offset in its page for P64 N128 (tiles start on page
        // boundaries).
        const index_t slice_row = PageSize >= Traits::kTileRows
                                      ? static_cast<index_t>(logical_tile_origin % PageSize)
                                  : PageSize == 64 ? (kRowsPerWave * wave) % PageSize
                                                   : 0;

        static_for<0, kFragmentsPerWave, 1>{}([&](auto i_fragment) {
            constexpr index_t kFragment = decltype(i_fragment)::value;

            // Per-wave real rows drive the absent-fragment decision and the
            // P16 per-fragment extent. For P>=128 the TDM box spans the whole
            // logical tile, so the source view must carry the tile-level extent
            // R; using the per-wave count would clamp waves 1..3 to zero rows.
            const index_t wave_rows = fragment_valid_rows(wave, kFragment, ids);
            const index_t tile_rows =
                clamp(ids.owned[0].valid_rows, index_t{0}, index_t{Traits::kTileRows});
            const index_t view_rows = kPerWavePage ? wave_rows : tile_rows;
            const index_t pad_rows  = kPerWavePage ? kFragmentRows : index_t{Traits::kTileRows};
            // KNOWN ISSUE (P16 only; mechanism not established; disclosed in CHANGELOG.md
            // Known issues):
            // On gfx1250, with both P16 fragment boxes in flight simultaneously and >1 workgroup
            // resident per WGP, repeated launches can produce differing outputs. Retiring fragment 0
            // (s_wait_tensorcnt<0>(), s_wait_dscnt<0>(), block_sync_lds<0>()) before issuing
            // fragment 1 eliminates that multi-fragment nondeterminism and leaves 1 descriptor in
            // flight per operand when load_tile_tdm returns (matching kKPrefetchTensorCount == 1 /
            // kVPrefetchTensorCount == 1). Separate from (a) the P16 3-workgroup/WGP residency cap
            // in GetLaunchDynamicSmemSize() (mechanism likewise not established) and (b) the
            // identified-cause Occ=2 depctr_va_vdst(0) WMMA operand-guard drains/fences in
            // fmha_page_tile_p16_d64_guard_waits_v and
            // fmha_page_tile_linear_d128_spills_raw_fences_v
            // (preventing compiler-counted depctr_va_vdst(N > 0) ds_load refills from racing with
            // out-of-order gfx1250 WMMA retirement under COMPILER_GUARDS_WMMA_OPERANDS == 1).
            // P >= 64 has kFragmentsPerWave == 1 so this fragment serialization compiles out.
            if constexpr(PageSize == 16)
            {
                if constexpr(kFragment != 0)
                {
                    s_wait_tensorcnt<0>();
                    s_wait_dscnt<0>();
                    block_sync_lds<0>();
                }
            }
            // An absent or empty fragment keeps a valid page-0 pointer and a zero
            // real extent: the descriptor still issues and reads no global row. Its
            // padded box rows rely on the descriptor's out-of-bounds fill (documented as
            // zero fill; not independently measured on this toolchain). For K the
            // mask then discards those rows (their scores become -inf); for V it does NOT -
            // V rows are multiplied by P, so a non-zero (e.g. NaN) row would propagate -
            // so correctness of the V tail depends on that zero fill.
            const index_t present_rows = kPerWavePage ? wave_rows : tile_rows;
            // In an SGPR (the row count comes from a clamp, which selects v_med3_i32): the page
            // address arithmetic below stays on the scalar unit.
            const index_t physical_page = amd_wave_read_first_lane(
                present_rows > 0 ? ids.owned[kFragment].physical_page : index_t{0});

            // Full 64-bit pointer rebase; never a 32-bit pool-relative offset. The
            // P>=128 distribution's (4,32) warp factor already contributes the
            // 32*wave source rows, so the rebase adds the slice offset only. P16
            // fragments always start at physical row 0 of their own page; a P64 slice
            // starts at row 0 or 32 of its page.
            const long_index_t page_elements =
                static_cast<long_index_t>(physical_page) * page_stride;
            long_index_t within_page = 0;
            if constexpr(PageSize >= 64)
            {
                within_page =
                    static_cast<long_index_t>(slice_row) * static_cast<long_index_t>(token_stride);
            }
            const T* fragment_src = pool_head_ptr + page_elements + within_page;

            // Real pre-padding global extent: the tile's real rows and the real D
            // columns. The padded row extent only reaches the box; the K column
            // tail is left to descriptor zero-fill and the V inserted padding is
            // skipped, so no neighbouring page is ever read. The slice bound
            // x + R <= P is checked before rebasing and is never this extent.
            const auto src_naive = make_naive_tensor_view<address_space_enum::global>(
                fragment_src,
                make_tuple(view_rows, index_t{HeadDim}),
                make_tuple(token_stride, index_t{1}),
                number<Alignment>{},
                number<1>{});
            const auto src_view = pad_tensor_view(src_naive,
                                                  make_tuple(number<pad_rows>{}, number<HeadDim>{}),
                                                  sequence<true, false>{});
            if constexpr(DrainLdsBeforeIssue && kFragment == 0)
                s_wait_dscnt<0>();

            if constexpr(kPerWavePage)
            {
                const auto fragment_lds = make_tile_window(
                    lds_view,
                    make_tuple(number<kFragmentRows>{}, number<kBoxWidth>{}),
                    {lds_origin.at(number<0>{}) + fragment_destination_row(wave, kFragment),
                     lds_origin.at(number<1>{})});

                const auto src_window = make_tile_window(
                    src_view,
                    make_tuple(number<kFragmentRows>{}, number<kBoxWidth>{}),
                    {0, 0},
                    detail::MakePageFragmentDistribution<kFragmentRows, kBoxWidth>());

                if constexpr(RematerializeStride)
                {
                    // The D128 dense fragment forwards the stride rematerialization
                    // flag to the existing ordinary tile_window path.
                    src_window.tdm_load_to_lds(
                        config,
                        fragment_lds,
                        make_null_tile_window(src_window.get_window_lengths()),
                        number<-1>{},
                        bool_constant<false>{},
                        bool_constant<true>{});
                }
                else
                {
                    load_tile_tdm(config, fragment_lds, src_window);
                }
            }
            else
            {
                const auto src_window =
                    make_tile_window(src_view,
                                     make_tuple(number<Traits::kTileRows>{}, number<kBoxWidth>{}),
                                     {0, 0},
                                     detail::MakePageN32RowDistribution<kBoxWidth, kRowsPerWave>());

                if constexpr(RematerializeStride)
                {
                    src_window.tdm_load_to_lds(
                        config,
                        lds_window,
                        make_null_tile_window(src_window.get_window_lengths()),
                        number<-1>{},
                        bool_constant<false>{},
                        bool_constant<true>{});
                }
                else
                {
                    load_tile_tdm(config, lds_window, src_window);
                }
            }
        });
    }
};

namespace detail {

template <typename QWindow, typename = void>
struct fmha_page_tile_has_q_pack_shift : std::false_type
{
};

template <typename QWindow>
struct fmha_page_tile_has_q_pack_shift<
    QWindow,
    std::void_t<decltype(std::declval<const QWindow&>().get_q_pack_shift())>> : std::true_type
{
};

template <typename QWindow, typename TdmConfig, typename LdsWindow, typename = void>
struct fmha_page_tile_has_load_to_lds : std::false_type
{
};

template <typename QWindow, typename TdmConfig, typename LdsWindow>
struct fmha_page_tile_has_load_to_lds<
    QWindow,
    TdmConfig,
    LdsWindow,
    std::void_t<decltype(std::declval<QWindow&>().load_to_lds(
        std::declval<const TdmConfig&>(), std::declval<LdsWindow&>()))>> : std::true_type
{
};

template <typename QWindow>
CK_TILE_HOST_DEVICE constexpr index_t fmha_page_tile_q_pack_shift(const QWindow& q_win)
{
    if constexpr(fmha_page_tile_has_q_pack_shift<QWindow>::value)
        return amd_wave_read_first_lane(q_win.get_q_pack_shift());
    else
        return 0;
}

} // namespace detail

// Q global-to-LDS TDM window supporting both 1D single-head tiles (pack_shift == 0) and 2D
// GQA head-packed tiles (pack_shift > 0, folding pack_g = 1 << pack_shift query heads of the
// same KV head into the M0 axis as [kM0 / pack_g, pack_g, kSubQKHeaddim]).
template <typename QDataType_, index_t kM0_, index_t kSubQKHeaddim_, index_t kNumWaves_ = 4>
struct FmhaPageTileQDramWindow
{
    using DataType                         = QDataType_;
    static constexpr index_t kM0           = kM0_;
    static constexpr index_t kSubQKHeaddim = kSubQKHeaddim_;
    static constexpr index_t kWaves        = kNumWaves_;
    static constexpr index_t kWaveRows     = kM0 / kWaves;
    static_assert(kM0 % kWaves == 0);

    const DataType* q_ptr_  = nullptr;
    index_t seqlen_q_       = 0;
    index_t stride_q_       = 0;
    index_t nhead_stride_q_ = 0;
    index_t q_origin_       = 0;
    index_t pack_shift_     = 0;

    CK_TILE_HOST_DEVICE static constexpr auto get_window_lengths()
    {
        return make_tuple(number<kM0>{}, number<kSubQKHeaddim>{});
    }

    CK_TILE_HOST_DEVICE constexpr auto get_window_origin() const
    {
        return make_multi_index(q_origin_, index_t{0});
    }

    CK_TILE_HOST_DEVICE constexpr index_t get_q_pack_shift() const { return pack_shift_; }

    template <typename TDMConfig, typename LdsWindow>
    CK_TILE_DEVICE void load_to_lds(const TDMConfig& config, LdsWindow&& lds_window) const
    {
#if defined(__HIP_DEVICE_COMPILE__)
        static_assert(CK_TILE_ENABLE_TDM_FEATURE,
                      "FmhaPageTileQDramWindow requires the gfx125 tensor data mover");
#endif
        const index_t wave = get_warp_id();
        if(wave >= kWaves)
            return;
        const auto& lds_view  = lds_window.get_bottom_tensor_view();
        const auto lds_origin = lds_window.get_window_origin();
        const auto lds_coord =
            make_tensor_coordinate(lds_view.get_tensor_descriptor(),
                                   make_multi_index(lds_origin.at(number<0>{}) + wave * kWaveRows,
                                                    lds_origin.at(number<1>{})));
        auto* dst_lds = lds_view.get_buffer_view().p_data_ + lds_coord.get_offset();

        const index_t shift = amd_wave_read_first_lane(pack_shift_);
        if(shift == 0)
        {
            const index_t wave_q0    = q_origin_ + wave * kWaveRows;
            const index_t valid_rows = clamp<index_t>(seqlen_q_ - wave_q0, 0, kWaveRows);
            const DataType* src_ptr =
                valid_rows > 0 ? (q_ptr_ + static_cast<long_index_t>(wave_q0) * stride_q_) : q_ptr_;
            const uint32_t dims[2]    = {static_cast<uint32_t>(kSubQKHeaddim),
                                         static_cast<uint32_t>(valid_rows)};
            const uint64_t strides[2] = {static_cast<uint64_t>(max(stride_q_, index_t{1})), 1};
            constexpr uint16_t box[2] = {static_cast<uint16_t>(kSubQKHeaddim),
                                         static_cast<uint16_t>(kWaveRows)};
            amd_tdm_load<amd_buffer_coherence_enum::coherence_default>(
                createTDMDescriptor<remove_cvref_t<DataType>, 2>(
                    src_ptr, dst_lds, dims, strides, box, config));
        }
        else
        {
            const index_t pack_g          = index_t{1} << shift;
            const index_t q_rows_per_wave = kWaveRows >> shift;
            const index_t wave_q0         = q_origin_ + wave * q_rows_per_wave;
            const index_t valid_q_rows    = clamp<index_t>(seqlen_q_ - wave_q0, 0, q_rows_per_wave);
            const DataType* src_ptr =
                valid_q_rows > 0 ? (q_ptr_ + static_cast<long_index_t>(wave_q0) * stride_q_)
                                 : q_ptr_;
            if(nhead_stride_q_ == kSubQKHeaddim)
            {
                const uint32_t row_elems  = static_cast<uint32_t>(pack_g * kSubQKHeaddim);
                const uint32_t dims[2]    = {row_elems, static_cast<uint32_t>(valid_q_rows)};
                const uint64_t strides[2] = {static_cast<uint64_t>(max(stride_q_, index_t{1})), 1};
                const uint16_t box[2]     = {static_cast<uint16_t>(row_elems),
                                             static_cast<uint16_t>(q_rows_per_wave)};
                amd_tdm_load<amd_buffer_coherence_enum::coherence_default>(
                    createTDMDescriptor<remove_cvref_t<DataType>, 2>(
                        src_ptr, dst_lds, dims, strides, box, config));
            }
            else
            {
                const uint32_t dims[3]    = {static_cast<uint32_t>(kSubQKHeaddim),
                                             static_cast<uint32_t>(pack_g),
                                             static_cast<uint32_t>(valid_q_rows)};
                const uint64_t strides[3] = {
                    static_cast<uint64_t>(max(nhead_stride_q_, index_t{1})),
                    static_cast<uint64_t>(max(stride_q_, index_t{1})),
                    0};
                const uint16_t box[3] = {static_cast<uint16_t>(kSubQKHeaddim),
                                         static_cast<uint16_t>(pack_g),
                                         static_cast<uint16_t>(q_rows_per_wave)};
                amd_tdm_load<amd_buffer_coherence_enum::coherence_default>(
                    createTDMDescriptor<remove_cvref_t<DataType>, 3>(
                        src_ptr, dst_lds, dims, strides, box, config));
            }
        }
    }
};

} // namespace ck_tile
