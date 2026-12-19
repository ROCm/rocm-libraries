// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <type_traits>

#include "ck_tile/core.hpp"

// Windows of a wave's weight stream that are loaded or loading at once (one is being computed).
// 3: two windows of loads in flight. Measured in example 67 against 2 (2026-12-11): TP1 951 ->
// 923 us, TP2 650 -> 624 us per layer. 4 raises the megakernel from 310 to 372 VGPRs.
#ifndef CK_TILE_MOE_DEPTH
#define CK_TILE_MOE_DEPTH 3
#endif
#ifndef CK_TILE_MOE_NT
#define CK_TILE_MOE_NT 0
#endif
// 1 (default): a wave streams its weights with the tensor data mover (one TENSOR_LOAD_TO_LDS per
// matrix and 256-K window, 2 KB) into a ring in LDS and reads its WMMA operands back from there.
// 0: it loads them 16 bytes a lane into registers (CK_TILE_MOE_DEPTH windows in rotation).
// CK_TILE_MOE_TDM_DEPTH windows are in LDS or on their way; 4 was no faster than 3.
// Measured in example 67 (2026-12-11, gate/up + down stage times): TP4 97 + 69 -> 66 + 54 us,
// TP1 layer 923 -> 721 us.
#ifndef CK_TILE_MOE_TDM
#define CK_TILE_MOE_TDM 1
#endif
#ifndef CK_TILE_MOE_TDM_DEPTH
#define CK_TILE_MOE_TDM_DEPTH 3
#endif
// 256-K windows that one TENSOR_LOAD_TO_LDS brings (1, 2, 4 or 8): a ring slot holds that many.
#ifndef CK_TILE_MOE_TDM_WINDOWS
#define CK_TILE_MOE_TDM_WINDOWS 1
#endif
// N > 0 (needs CK_TILE_MOE_TDM): a workgroup copies the rows of up to N tokens of the expert (the
// whole K range and its scales) into LDS once per work item, and every wave reads its WMMA B
// operands from there. An expert with more routes streams its weights once per N tokens.
// 0 (default): every lane loads its token window from global memory one window ahead, 16 tokens
// a pass. Measured in example 67 at TP4 (2026-12-14): N = 4 is no faster, 399.1 us per layer
// against 394.5 us (gate/up 57.5 -> 60.9 us, down 45.8 -> 46.4 us), so the token loads are not
// what the stream waits for.
#ifndef CK_TILE_MOE_TOK_LDS
#define CK_TILE_MOE_TOK_LDS 0
#endif
namespace ck_tile {

/// @file
/// Weight-streaming MX GEMV for MoE experts at decode M (a few tokens per expert), gfx1250.
///
/// One wave computes C[16 weight rows, 16 tokens] += W[rows, K] * X[tokens, K]^T with
/// v_wmma_scale_f32_16x16x128_f8f6f4: W is MXFP4 (e2m1, 2 per byte, row-major [N, K/2]) and is
/// the WMMA A operand; X is MX fp8 (row-major [rows, K]) and is the B operand. Both carry one e8m0
/// scale per 32 along K ([rows, K/32]). The 16 WMMA columns are tokens, so with 1-2 tokens per
/// expert most of B is padding, but the streamed operand (W) is dense and each lane's C holds 8
/// consecutive output features of one token (one 8 to 16 byte store in the epilogue).
///
/// Register layouts follow ck_tile's gfx125 WmmaTraits (LayoutFromNon8BitMixPrec for e2m1,
/// LayoutFrom8BitMixPrec for fp8; lane = half * 16 + row):
///   A (e2m1): lane (row, h) dword d, nibble i (low nibble first): K = 64 (d / 4) + 32 h + 8 (d %
///   4) + i B (fp8):  lane (col, h) byte i:                                K = 32 (i / 16) + 16 h +
///   i % 16 scale:    byte b of a lane's int32 scales K block [32 b, 32 b + 32) (same in both
///   halves) C:        lane (col, h) element v: row 8 h + v, column col
///
/// The K order inside a WMMA only has to agree between A, B and the scales, so a lane loads a
/// contiguous 64-byte run of its weight row: a "window" is 256 K (two WMMAs) split into eight
/// 32-K blocks, and logical block b of WMMA j is block window_block(j, b) of the window. Lane half
/// h then holds window blocks 4h..4h+3 of A (bytes [64 h, 64 h + 64) of the 128-byte row window);
/// B and the scales follow the same block permutation (b_chunk_byte, select_scales).
///
/// The A/B/scale layouts above were verified on MI450 (single-product probes are exact). The
/// instruction does not add its 128 scaled products exactly: with a wide dynamic range among
/// them the result comes out low (truncation) by up to ~2^-9.5 of the largest product, which the
/// example's reference tolerance models (WmmaErr in example 62).
/// TODO(megakernel): bf16 activations (dequantise W to bf16, v_wmma_f32_16x16x32_bf16) and A4W4
/// (e2m1 B, same instruction).
namespace moe_mx {

inline constexpr index_t kWmmaK       = 128;
inline constexpr index_t kWindowK     = 256;
inline constexpr index_t kScaleBlock  = 32;
inline constexpr index_t kWindowBlock = kWindowK / kScaleBlock; // 8
inline constexpr index_t kWaveRows    = 16;                     // weight rows (features) per wave
inline constexpr index_t kWaveTokens  = 16;                     // token columns per WMMA

/// Window block (0..7) that holds logical K block @p b (0..3) of WMMA @p j (0..1) of a window.
CK_TILE_HOST_DEVICE constexpr index_t window_block(index_t j, index_t b)
{
    return 4 * (b % 2) + 2 * j + b / 2;
}

/// The lane's int32 scale operand of WMMA @p j from the window's 8 scale bytes (lo = blocks 0-3,
/// hi = blocks 4-7): bytes (lo[2j], hi[2j], lo[2j+1], hi[2j+1]).
CK_TILE_HOST_DEVICE uint32_t select_scales(uint32_t lo, uint32_t hi, index_t j)
{
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(hi, lo, j == 0 ? 0x05010400u : 0x07030602u);
#else
    uint32_t r = 0;
    for(index_t b = 0; b < 4; ++b)
    {
        const index_t blk = window_block(j, b);
        const uint32_t v  = ((blk < 4 ? lo : hi) >> (8 * (blk % 4))) & 0xFFu;
        r |= v << (8 * b);
    }
    return r;
#endif
}

/// Byte offset in the 128-byte row window (256 K of e2m1) of the 16 bytes that fill dwords
/// [4 c, 4 c + 4) of A operand @p j (8 dwords) in lane half @p half. A lane's two operands are
/// its contiguous 64 bytes [64 half, 64 half + 64).
CK_TILE_HOST_DEVICE constexpr index_t a_chunk_byte(index_t j, index_t c, index_t half)
{
    return 64 * half + 32 * j + 16 * c;
}

/// Byte offset in the 256-byte fp8 window (256 K) of the 16 bytes that fill dwords
/// [4 s, 4 s + 4) of B operand @p j (16 dwords) in lane half @p half.
CK_TILE_HOST_DEVICE constexpr index_t b_chunk_byte(index_t j, index_t s, index_t half)
{
    return 32 * window_block(j, s) + 16 * half;
}

template <typename T>
struct f8f6f4_format;
template <>
struct f8f6f4_format<fp8_t>
{
    static constexpr int value = 0; // E4M3
};
template <>
struct f8f6f4_format<bf8_t>
{
    static constexpr int value = 1; // E5M2
};
template <>
struct f8f6f4_format<pk_fp4_t>
{
    static constexpr int value = 4; // E2M1
};

/// The scale of an MX block whose largest magnitude is @p amax, as ck_tile's cast_tile_mx_wmma
/// computes it (ops/fmha/block/cast_tile_mx.hpp; it is not a separate function there): the
/// smallest power of two >= amax / max(T), at least 2^-126 (an all-zero block would round to
/// 0, which is not an e8m0 value). type_convert<e8m0_t> of it is the stored scale byte.
template <typename T>
CK_TILE_HOST_DEVICE float mx_scale(float amax)
{
    // A literal: type_convert<float>(numeric<T>::max()) is not constexpr.
    constexpr float rcp_max = 1.0f / (std::is_same_v<T, fp8_t> ? 448.0f : 57344.0f);
    const float scale =
        bit_cast<float>((bit_cast<uint32_t>(amax * rcp_max) + numeric_traits<float>::mant_mask) &
                        numeric_traits<float>::head_mask);
    return max(scale, numeric<float>::min());
}

/// The bf16 the MoE phases store and round through: round to nearest even, ck_tile's
/// bf16_rounding_mode::standard (its default float -> bf16 conversion truncates).
inline constexpr bf16_rounding_mode kRounding = bf16_rounding_mode::standard;

/// fp32 -> bf16 (nearest even) -> fp32.
CK_TILE_HOST_DEVICE float bf16_round(float f)
{
    return type_convert<float>(float_to_bf16<kRounding>(f));
}

/// One wave's share of an expert GEMV: kNumMats weight matrices (gate and up share the tokens)
/// times one group of up to 16 tokens over K range [k_begin, k_end), multiples of kWindowK.
///
/// @tparam ActType fp8_t or bf8_t (MX, e8m0 per 32).
template <typename ActType, index_t kNumMats>
struct mx_gemv_wave
{
    static_assert(std::is_same_v<ActType, fp8_t> || std::is_same_v<ActType, bf8_t>,
                  "TODO: bf16 activations (dequantised W) and A4W4 (e2m1 B)");

    /// One window's operands, loaded straight into WMMA operand order.
    struct Window
    {
        int32x8_t w[kNumMats][2]; // A of WMMA j
        uint32x2_t ws[kNumMats];  // weight scales of window blocks 0-3, 4-7
        int32x16_t x[2];          // B of WMMA j
        uint32x2_t xs;
    };

    CK_TILE_DEVICE static void ClearTokens(Window& win)
    {
        win.x[0] = int32x16_t{0};
        win.x[1] = int32x16_t{0};
        win.xs   = uint32x2_t{0, 0};
    }

    /// @param w_row   per matrix, this lane's weight row (K/2 bytes)
    /// @param ws_row  per matrix, this lane's weight scale row (K/32 bytes)
    /// @param x_row   this lane's token row (K bytes); only read when @p x_valid
    /// @param xs_row  this lane's token scale row (K/32 bytes)
    CK_TILE_DEVICE static void Load(Window& win,
                                    const uint8_t* const (&w_row)[kNumMats],
                                    const uint8_t* const (&ws_row)[kNumMats],
                                    const uint8_t* x_row,
                                    const uint8_t* xs_row,
                                    bool x_valid,
                                    index_t half,
                                    index_t k)
    {
        static_for<0, kNumMats, 1>{}([&](auto m) {
            static_for<0, 2, 1>{}([&](auto j) {
                static_for<0, 2, 1>{}([&](auto c) {
                // Weights are read once per launch: stream them past the caches.
#if CK_TILE_MOE_NT
                    const int32x4_t v =
                        __builtin_nontemporal_load(reinterpret_cast<const int32x4_t*>(
                            w_row[m] + k / 2 + a_chunk_byte(j, c, half)));
#else
                    const int32x4_t v = *reinterpret_cast<const int32x4_t*>(
                        w_row[m] + k / 2 + a_chunk_byte(j, c, half));
#endif
                    static_for<0, 4, 1>{}(
                        [&](auto d) { win.w[m][j][4 * c.value + d.value] = v[d.value]; });
                });
            });
            win.ws[m] = *reinterpret_cast<const uint32x2_t*>(ws_row[m] + k / kScaleBlock);
        });
        // Padding token lanes load nothing; their C columns are discarded.
        if(x_valid)
        {
            static_for<0, 2, 1>{}([&](auto j) {
                static_for<0, 4, 1>{}([&](auto s) {
                    const int32x4_t v =
                        *reinterpret_cast<const int32x4_t*>(x_row + k + b_chunk_byte(j, s, half));
                    static_for<0, 4, 1>{}(
                        [&](auto d) { win.x[j][4 * s.value + d.value] = v[d.value]; });
                });
            });
            win.xs = *reinterpret_cast<const uint32x2_t*>(xs_row + k / kScaleBlock);
        }
    }

    CK_TILE_DEVICE static void Compute(const Window& win, fp32x8_t (&acc)[kNumMats])
    {
#if defined(__gfx125__)
        static_for<0, 2, 1>{}([&](auto j) {
            const uint32_t b_sc = select_scales(win.xs[0], win.xs[1], j);
            static_for<0, kNumMats, 1>{}([&](auto m) {
                const uint32_t a_sc = select_scales(win.ws[m][0], win.ws[m][1], j);
                // e2m1 uses the low 8 dwords of the 16-dword operand.
                const int32x16_t a = __builtin_shufflevector(win.w[m][j],
                                                             int32x8_t{0},
                                                             0,
                                                             1,
                                                             2,
                                                             3,
                                                             4,
                                                             5,
                                                             6,
                                                             7,
                                                             8,
                                                             9,
                                                             10,
                                                             11,
                                                             12,
                                                             13,
                                                             14,
                                                             15);
                acc[m] =
                    __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(f8f6f4_format<pk_fp4_t>::value,
                                                                     a,
                                                                     f8f6f4_format<ActType>::value,
                                                                     win.x[j],
                                                                     0, // C modifier
                                                                     acc[m],
                                                                     0, // scale A lane select
                                                                     0, // scale A format: e8m0
                                                                     static_cast<int32_t>(a_sc),
                                                                     0, // scale B lane select
                                                                     0, // scale B format: e8m0
                                                                     static_cast<int32_t>(b_sc),
                                                                     false,  // reuse A
                                                                     false); // reuse B
            });
        });
#else
        ignore = win;
        ignore = acc;
#endif
    }

    // ---- Weights through the tensor data mover (CK_TILE_MOE_TDM) ----------------------------
    // Ring of one wave: kTdmDepth slots of kNumMats weight tiles (16 rows x 128 bytes per 256-K
    // window, kTdmWin windows), then kNumMats scale tiles (16 rows x the wave's K range / 32
    // bytes). Rows are padded by 16 bytes in LDS so the 32 lanes of a read spread over the banks.
    static constexpr index_t kTdmDepth   = CK_TILE_MOE_TDM_DEPTH;
    static constexpr index_t kTdmWin     = CK_TILE_MOE_TDM_WINDOWS; // windows per load and slot
    static constexpr index_t kTdmPad     = 16;
    static constexpr index_t kWRowBytes  = kTdmWin * kWindowK / 2;
    static constexpr index_t kWRowPitch  = kWRowBytes + kTdmPad;
    static constexpr index_t kWTileBytes = kWaveRows * kWRowPitch;
    template <index_t kKPerWave>
    static constexpr index_t kSRowBytes = kKPerWave / kScaleBlock;
    template <index_t kKPerWave>
    static constexpr index_t kSRowPitch = kSRowBytes<kKPerWave> + kTdmPad;
    template <index_t kKPerWave>
    static constexpr index_t kTdmRingBytes =
        kNumMats * (kTdmDepth * kWTileBytes + kWaveRows * kSRowPitch<kKPerWave>);

    /// One TENSOR_LOAD_TO_LDS of @p rows rows of @p row_bytes bytes (row stride @p stride bytes in
    /// global memory) to LDS address @p lds, padded there by kTdmPad after every row.
    CK_TILE_DEVICE static void
    TdmTile(const uint8_t* src, long_index_t stride, uint32_t lds, index_t row_bytes, index_t rows)
    {
        const uint32_t dims[2]    = {static_cast<uint32_t>(row_bytes), static_cast<uint32_t>(rows)};
        const uint64_t strides[2] = {static_cast<uint64_t>(stride), 0};
        const uint16_t box[2]     = {static_cast<uint16_t>(row_bytes), static_cast<uint16_t>(rows)};
        TDMConfig cfg{};
        cfg.pad_enable  = true;
        cfg.pad_config  = make_tdm_lds_padding_config(row_bytes, kTdmPad);
        const auto desc = createTDMDescriptor<uint8_t, 2>(
            src, reinterpret_cast<void*>(static_cast<uintptr_t>(lds)), dims, strides, box, cfg);
        amd_tdm_load(desc);
    }

    /// The token operands of one window (B and its scales), loaded as Load() does.
    struct TokenWindow
    {
        int32x16_t x[2];
        uint32x2_t xs;
    };

    template <typename V>
    CK_TILE_DEVICE static V LoadAs(const uint8_t* p)
    {
        return *reinterpret_cast<const V*>(p);
    }
    template <typename V>
    CK_TILE_DEVICE static V LoadAs(const CK_TILE_LDS_ADDR char* p)
    {
        return *reinterpret_cast<const CK_TILE_LDS_ADDR V*>(p);
    }

    /// @tparam XPtr const uint8_t* (the token row in global memory) or const CK_TILE_LDS_ADDR
    ///              char* (its copy in LDS)
    template <typename XPtr>
    CK_TILE_DEVICE static void
    LoadTokens(TokenWindow& t, XPtr x_row, XPtr xs_row, bool x_valid, index_t half, index_t k)
    {
        t.x[0] = int32x16_t{0};
        t.x[1] = int32x16_t{0};
        t.xs   = uint32x2_t{0, 0};
        if(x_valid)
        {
            static_for<0, 2, 1>{}([&](auto j) {
                static_for<0, 4, 1>{}([&](auto s) {
                    const int32x4_t v = LoadAs<int32x4_t>(x_row + k + b_chunk_byte(j, s, half));
                    static_for<0, 4, 1>{}(
                        [&](auto d) { t.x[j][4 * s.value + d.value] = v[d.value]; });
                });
            });
            t.xs = LoadAs<uint32x2_t>(xs_row + k / kScaleBlock);
        }
    }

    // ---- Token rows in LDS (CK_TILE_MOE_TOK_LDS) --------------------------------------------
    // One block per workgroup: the token rows (kK bytes each), then their scale rows (kK / 32
    // bytes each). Rows are padded by 32 bytes so the lanes of a read (token t, half h: 16 bytes
    // at the same offset of row t, 16 h further on) spread over the banks.
    static constexpr index_t kTokPad = 32;
    template <index_t kK>
    static constexpr index_t kTokRowPitch = kK + kTokPad;
    template <index_t kK>
    static constexpr index_t kTokScalePitch = kK / kScaleBlock + kTokPad;
    template <index_t kK, index_t kRows>
    static constexpr index_t kTokBlockBytes = kRows * (kTokRowPitch<kK> + kTokScalePitch<kK>);

    /// Run() with the weights and their scales streamed by the tensor data mover.
    ///
    /// A stream starts cold: its first window is one HBM round trip away. So a wave may start the
    /// next stream (the first loads of the weights it will be called with next) once its last
    /// window is in registers, and they arrive during this item's epilogue.
    /// @param w_tile   per matrix, row 0 of this wave's 16 weight rows (K/2 bytes a row)
    /// @param ws_tile  per matrix, row 0 of this wave's 16 weight scale rows (K/32 bytes a row)
    /// @param w_stride   bytes between two weight rows
    /// @param ws_stride  bytes between two scale rows
    /// @param x_row    this lane's token row (K bytes) and
    /// @param xs_row   its scale row, in global memory (const uint8_t*: loaded a window ahead)
    ///                 or in LDS (const CK_TILE_LDS_ADDR char*: read in the window that uses
    ///                 them); only read when @p x_valid
    /// @param ring     this wave's kTdmRingBytes of LDS
    /// @param started  the previous RunTdm on this ring already issued this stream's first loads
    /// @param next     start the stream of next_w / next_ws before returning
    template <index_t kKPerWave, typename XPtr>
    CK_TILE_DEVICE static void RunTdm(const uint8_t* const (&w_tile)[kNumMats],
                                      const uint8_t* const (&ws_tile)[kNumMats],
                                      long_index_t w_stride,
                                      long_index_t ws_stride,
                                      XPtr x_row,
                                      XPtr xs_row,
                                      bool x_valid,
                                      index_t k_begin,
                                      CK_TILE_LDS_ADDR char* ring,
                                      fp32x8_t (&acc)[kNumMats],
                                      bool started,
                                      bool next,
                                      const uint8_t* const (&next_w)[kNumMats],
                                      const uint8_t* const (&next_ws)[kNumMats])
    {
        static_assert(kKPerWave % (kTdmWin * kWindowK) == 0);
        static_assert((kTdmWin & (kTdmWin - 1)) == 0, "the LDS row padding needs a power of two");
        constexpr index_t kWindows = kKPerWave / kWindowK;
        constexpr index_t kLoads   = kWindows / kTdmWin; // weight loads per matrix
        constexpr index_t kDepth   = kTdmDepth < kLoads ? kTdmDepth : kLoads;
        constexpr index_t kSBytes  = kSRowBytes<kKPerWave>;
        constexpr index_t kSPitch  = kSRowPitch<kKPerWave>;
        static_assert(kSBytes >= 8 && (kSBytes & (kSBytes - 1)) == 0,
                      "the LDS row padding needs a power-of-two scale row");
        const index_t lane = static_cast<index_t>(__lane_id());
        const index_t row  = lane % kWaveRows;
        const index_t half = lane / kWaveTokens;

        const uint32_t ring_addr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ring));
        const auto slot_addr     = [&](index_t slot, index_t m) {
            return ring_addr + static_cast<uint32_t>((slot * kNumMats + m) * kWTileBytes);
        };
        CK_TILE_LDS_ADDR char* const scales = ring + kDepth * kNumMats * kWTileBytes;
        // Load n of the stream: windows [n * kTdmWin, (n + 1) * kTdmWin) into slot n % kDepth.
        const auto issue_window = [&](const uint8_t* const(&wt)[kNumMats], index_t n) {
            static_for<0, kNumMats, 1>{}([&](auto m) {
                TdmTile(wt[m.value] + (k_begin + n * kTdmWin * kWindowK) / 2,
                        w_stride,
                        slot_addr(n % kDepth, m.value),
                        kWRowBytes,
                        kWaveRows);
            });
        };
        // The scale rows of the wave's whole K range first, then the first kDepth - 1 loads.
        const auto start_stream = [&](const uint8_t* const(&wt)[kNumMats],
                                      const uint8_t* const(&wst)[kNumMats]) {
            static_for<0, kNumMats, 1>{}([&](auto m) {
                TdmTile(wst[m.value] + k_begin / kScaleBlock,
                        ws_stride,
                        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(scales)) +
                            static_cast<uint32_t>(m.value * kWaveRows * kSPitch),
                        kSBytes,
                        kWaveRows);
            });
            static_for<0, kDepth - 1, 1>{}([&](auto d) { issue_window(wt, d.value); });
        };
        if(!started)
            start_stream(w_tile, ws_tile);

        // Tokens from global memory take two buffers in rotation: a window's load is issued one
        // window ahead, and the wave still waits for it when it comes back later than a window
        // takes. Tokens in LDS are read where they are used.
        constexpr bool kTokLds = !std::is_same_v<XPtr, const uint8_t*>;
        TokenWindow tok[kTokLds ? 1 : 2];
        if constexpr(!kTokLds)
            LoadTokens(tok[0], x_row, xs_row, x_valid, half, k_begin);

        static_for<0, kWindows, 1>{}([&](auto i) {
            constexpr index_t l    = i.value / kTdmWin; // the load that holds window i
            constexpr index_t n    = l + kDepth - 1;
            constexpr index_t kTok = kTokLds ? 0 : i.value % 2;
            if constexpr(i.value % kTdmWin == 0 && n < kLoads)
            {
                // Slot n % kDepth held load n - kDepth: its operands are in registers by now.
#if defined(__gfx125__)
                llvm_amdgcn_s_wait_dscnt(0);
                asm volatile("" ::: "memory");
#endif
                issue_window(w_tile, n);
            }
            if constexpr(kTokLds)
                LoadTokens(tok[0], x_row, xs_row, x_valid, half, k_begin + i.value * kWindowK);
            if constexpr(i.value % kTdmWin == 0)
            {
                // Loads issued so far, in order: the scales, then loads 0 .. min(n, kLoads - 1).
                constexpr index_t kIssued = (n < kLoads ? n : kLoads - 1) + 1;
                s_wait_tensorcnt<(kIssued - (l + 1)) * kNumMats>();
            }

            Window win;
            win.x[0] = tok[kTok].x[0];
            win.x[1] = tok[kTok].x[1];
            win.xs   = tok[kTok].xs;
            static_for<0, kNumMats, 1>{}([&](auto m) {
                const CK_TILE_LDS_ADDR char* tile =
                    ring + ((l % kDepth) * kNumMats + m.value) * kWTileBytes + row * kWRowPitch +
                    (i.value % kTdmWin) * (kWindowK / 2);
                static_for<0, 2, 1>{}([&](auto j) {
                    static_for<0, 2, 1>{}([&](auto c) {
                        const int32x4_t v = *reinterpret_cast<const CK_TILE_LDS_ADDR int32x4_t*>(
                            tile + a_chunk_byte(j.value, c.value, half));
                        static_for<0, 4, 1>{}(
                            [&](auto d) { win.w[m][j][4 * c.value + d.value] = v[d.value]; });
                    });
                });
                win.ws[m] = *reinterpret_cast<const CK_TILE_LDS_ADDR uint32x2_t*>(
                    scales + (m.value * kWaveRows + row) * kSPitch +
                    i.value * (kWindowK / kScaleBlock));
            });
            // The next window's tokens load during this window's WMMAs.
            if constexpr(i.value + 1 < kWindows)
            {
                if constexpr(!kTokLds)
                    LoadTokens(tok[(i.value + 1) % 2],
                               x_row,
                               xs_row,
                               x_valid,
                               half,
                               k_begin + (i.value + 1) * kWindowK);
            }
            else if(next)
            {
                // The last window and its scales are in registers: the ring is free.
#if defined(__gfx125__)
                llvm_amdgcn_s_wait_dscnt(0);
                asm volatile("" ::: "memory");
#endif
                start_stream(next_w, next_ws);
            }
            Compute(win, acc);
        });
    }

    /// acc[m] += W_m[rows] * X[tokens]^T over K [k_begin, k_begin + kKPerWave): fully unrolled,
    /// CK_TILE_MOE_DEPTH windows in rotation so the loads of the next ones are in flight during
    /// the WMMAs.
    template <index_t kKPerWave>
    CK_TILE_DEVICE static void Run(const uint8_t* const (&w_row)[kNumMats],
                                   const uint8_t* const (&ws_row)[kNumMats],
                                   const uint8_t* x_row,
                                   const uint8_t* xs_row,
                                   bool x_valid,
                                   index_t k_begin,
                                   fp32x8_t (&acc)[kNumMats])
    {
        static_assert(kKPerWave % kWindowK == 0);
        constexpr index_t kWindows = kKPerWave / kWindowK;
        const index_t half         = static_cast<index_t>(__lane_id()) / kWaveTokens;
        constexpr index_t kDepth   = CK_TILE_MOE_DEPTH < kWindows ? CK_TILE_MOE_DEPTH : kWindows;
        Window win[kDepth];
        static_for<0, kDepth, 1>{}([&](auto d) { ClearTokens(win[d.value]); });
        static_for<0, kDepth - 1, 1>{}([&](auto d) {
            Load(win[d.value],
                 w_row,
                 ws_row,
                 x_row,
                 xs_row,
                 x_valid,
                 half,
                 k_begin + d.value * kWindowK);
        });
        static_for<0, kWindows, 1>{}([&](auto i) {
            constexpr index_t n = i.value + kDepth - 1;
            if constexpr(n < kWindows)
                Load(win[n % kDepth],
                     w_row,
                     ws_row,
                     x_row,
                     xs_row,
                     x_valid,
                     half,
                     k_begin + n * kWindowK);
            Compute(win[i.value % kDepth], acc);
        });
    }
};

} // namespace moe_mx
} // namespace ck_tile
