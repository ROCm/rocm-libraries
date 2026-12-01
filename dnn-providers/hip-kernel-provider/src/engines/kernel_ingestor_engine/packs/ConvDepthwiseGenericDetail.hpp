// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

/**
 * @file ConvDepthwiseGenericDetail.hpp
 * @brief The host-side launch rules of CONV_DEPTHWISE_GENERIC_FWD: the shape gate, the tile and
 *        grid sizing of each kernel variant and the variant heuristic.
 *
 * Only ConvDepthwiseGenericNative.cpp and its unit tests include this header. The rules are
 * pure integer arithmetic, so the tests can check their invariants without a device.
 *
 * The rules are the MIOpen solver's (ConvGenericDepthwiseFwd2D, ROCm/rocm-libraries#13683).
 */
namespace hip_kernel_provider::kernel_ingestor_engine::conv_depthwise_generic::detail
{

inline constexpr int BLOCK_SIZE = 256;
// 32 KiB of LDS per workgroup leaves room for several workgroups per CU.
inline constexpr int LDS_FLOATS = 8192;
// Register footprint bounds for the unrolled filter loops.
inline constexpr int MAX_FILTER = 15;
inline constexpr int MAX_STRIDE = 8;
inline constexpr int MAX_DILATION = 8;
inline constexpr int64_t INT_LIMIT = std::numeric_limits<int32_t>::max();

/// The geometry of one 2D depthwise forward convolution, narrowed to the kernel's int fields.
struct DepthwiseArgs
{
    int n = 0;
    int c = 0;
    int hi = 0;
    int wi = 0;
    int ho = 0;
    int wo = 0;
    int kh = 0;
    int kw = 0;
    int sh = 0;
    int sw = 0;
    int dh = 0;
    int dw = 0;
    int ph = 0;
    int pw = 0;
};

/// One launch of one variant: the kernel's compile-time vo, its tile and grid.
struct GenericConfig
{
    bool useLds = false;
    int vo = 4;
    int tileH = 0;
    int tileW = 0;
    int tilePlanes = 0;
    int ldsPitch = 0;
    int tilesW = 0;
    int tilesH = 0;
    int strips = 0;
    /// Workgroups of BLOCK_SIZE threads.
    int64_t grid = 0;
};

// The admitted shapes reach INT32_MAX in a single dimension, so every ceiling, every tile
// count and every row-balancing sum below is formed in int64 and narrowed only once the value
// is known to fit.
inline int64_t ceilDiv(int64_t v, int64_t m)
{
    return v / m + (v % m != 0 ? 1 : 0);
}

inline int64_t roundUp(int64_t v, int64_t m)
{
    return ceilDiv(v, m) * m;
}

inline int64_t span4(int vo, int sw, int fx, int dw)
{
    return roundUp(static_cast<int64_t>(vo - 1) * sw + static_cast<int64_t>(fx - 1) * dw + 1, 4);
}

/// The launch of @p useLds on the problem @p a describes (MakeGenericConfig of the solver), or
/// nullopt when it cannot be launched (index or grid size limits).
inline std::optional<GenericConfig> makeGenericConfig(const DepthwiseArgs& a, bool useLds)
{
    const int64_t planes = int64_t{a.n} * a.c;
    const int64_t ho = a.ho;
    const int64_t wo = a.wo;
    const int fy = a.kh;
    const int fx = a.kw;
    const int sh = a.sh;
    const int sw = a.sw;
    const int dh = a.dh;
    const int dw = a.dw;
    if(planes < 1 || ho < 1 || wo < 1)
    {
        return std::nullopt;
    }
    // This launcher does not support grids above 2^31 work-items.
    constexpr int64_t MAX_THREADS = INT_LIMIT;

    GenericConfig cfg;
    cfg.useLds = useLds;
    if(!useLds)
    {
        // Two outputs per thread for strided filters, eight for narrow rows.
        if(sw > 1)
        {
            cfg.vo = 2;
        }
        else
        {
            cfg.vo = wo <= 16 ? 8 : 4;
        }
        const int64_t strips = ceilDiv(wo, cfg.vo);
        // planes and ho each fit int32. Divide first so their product cannot wrap int64.
        if(planes > MAX_THREADS / ho)
        {
            return std::nullopt;
        }
        const int64_t threads = planes * ho * strips + BLOCK_SIZE - 1;
        if(threads > MAX_THREADS)
        {
            return std::nullopt;
        }
        cfg.strips = static_cast<int>(strips);
        cfg.grid = threads / BLOCK_SIZE;
        return cfg;
    }

    cfg.vo = (sw == 1 && wo >= 32) ? 8 : 4;
    const auto inRows
        = [&](int64_t th) { return (th - 1) * sh + static_cast<int64_t>(fy - 1) * dh + 1; };
    const auto pitch = [&](int64_t tw) {
        const int64_t cols = (tw - 1) * sw + static_cast<int64_t>(fx - 1) * dw + 1;
        const int64_t end = (tw / cfg.vo - 1) * cfg.vo * sw + span4(cfg.vo, sw, fx, dw);
        return roundUp(std::max(cols, end), 4);
    };
    const auto ldsNeed = [&](int64_t th, int64_t tw, int64_t pb) {
        return pb * (inRows(th) * pitch(tw) + static_cast<int64_t>(fy) * fx);
    };

    // One strip of vo outputs per thread: aim for 256 strips per workgroup.
    int64_t tileW = std::min(roundUp(wo, cfg.vo), static_cast<int64_t>(64 * cfg.vo));
    while(tileW > cfg.vo && ldsNeed(1, tileW, 1) > LDS_FLOATS)
    {
        tileW -= cfg.vo;
    }
    if(ldsNeed(1, tileW, 1) > LDS_FLOATS)
    {
        return std::nullopt;
    }
    const int64_t strips = tileW / cfg.vo;
    int64_t tileH = std::min(ho, ceilDiv(BLOCK_SIZE, strips));
    tileH = ceilDiv(ho, ceilDiv(ho, tileH)); // balance the row tiles
    while(tileH > 1 && ldsNeed(tileH, tileW, 1) > LDS_FLOATS)
    {
        --tileH;
    }

    const int64_t tilesW = ceilDiv(wo, tileW);
    const int64_t tilesH = ceilDiv(ho, tileH);
    int64_t tilePlanes = 1;
    if(tileH == ho && tilesW == 1)
    {
        // Small planes: several planes per workgroup, while keeping enough workgroups to fill
        // the GPU.
        tilePlanes = std::max<int64_t>(1, BLOCK_SIZE / (ho * strips));
        while(tilePlanes > 1 && ldsNeed(tileH, tileW, tilePlanes) > LDS_FLOATS)
        {
            --tilePlanes;
        }
        while(tilePlanes > 1 && ceilDiv(planes, tilePlanes) < 1024)
        {
            tilePlanes = (tilePlanes + 1) / 2;
        }
    }
    cfg.tileH = static_cast<int>(tileH);
    cfg.tileW = static_cast<int>(tileW);
    cfg.tilePlanes = static_cast<int>(tilePlanes);
    cfg.ldsPitch = static_cast<int>(pitch(tileW));
    cfg.tilesW = static_cast<int>(tilesW);
    cfg.tilesH = static_cast<int>(tilesH);
    // tilesW * tilesH is bounded by the output plane, which fits int32, so multiplying by the
    // plane-tile count stays well inside int64.
    const int64_t blocks = tilesW * tilesH * ceilDiv(planes, tilePlanes);
    if(blocks > MAX_THREADS / BLOCK_SIZE)
    {
        return std::nullopt;
    }
    cfg.grid = blocks;
    return cfg;
}

/// The solver's variant heuristic (GenericPrefersLds): reading through the cache wins for 3x3
/// filters with stride, for narrow rows and for small problems. LDS staging wins otherwise.
inline bool genericPrefersLds(const DepthwiseArgs& a)
{
    const int64_t taps = int64_t{a.kh} * a.kw;
    const int64_t wo = a.wo;
    const int64_t outputs = int64_t{a.n} * a.c * a.ho * a.wo;
    if(wo <= 8)
    {
        return false;
    }
    if(taps <= 9 && (a.sw > 1 || wo <= 32 || outputs < (int64_t{1} << 20)))
    {
        return false;
    }
    return true;
}

/// True for the variant HeuristicInit of the solver picks.
inline bool isPreferredVariant(const DepthwiseArgs& a, bool useLds)
{
    const bool directOk = makeGenericConfig(a, false).has_value();
    const bool ldsOk = makeGenericConfig(a, true).has_value();
    // HeuristicInit takes the preferred variant when it can launch, else the other one.
    const bool chosenLds = genericPrefersLds(a) ? ldsOk : (!directOk && ldsOk);
    return chosenLds == useLds;
}

/// The solver's shape gate (IsGenericDepthwiseFwdShapeSupported) on top of what the parser
/// already checked: filter, stride and dilation limits, and per-plane extents within 32 bits.
inline bool shapeSupported(const DepthwiseArgs& a)
{
    if(a.kh < 1 || a.kw < 1 || a.kh > MAX_FILTER || a.kw > MAX_FILTER)
    {
        return false;
    }
    if(a.sh < 1 || a.sw < 1 || a.sh > MAX_STRIDE || a.sw > MAX_STRIDE || a.dh < 1 || a.dw < 1
       || a.dh > MAX_DILATION || a.dw > MAX_DILATION)
    {
        return false;
    }
    if(a.ph < 0 || a.pw < 0)
    {
        return false;
    }
    if(a.n < 1 || a.c < 1 || a.ho < 1 || a.wo < 1 || a.hi < 1 || a.wi < 1)
    {
        return false;
    }
    // The kernel forms the input row (ho_idx * sh - ph + ky * dh) and column in 32 bits. The
    // farthest tap of the last output and the padded input extent must stay in range, or the
    // index wraps and reads the wrong element.
    const int64_t rowReach = int64_t{a.ho - 1} * a.sh + int64_t{a.kh - 1} * a.dh;
    const int64_t colReach = int64_t{a.wo - 1} * a.sw + int64_t{a.kw - 1} * a.dw;
    const int64_t paddedH = int64_t{a.hi} + 2 * int64_t{a.ph};
    const int64_t paddedW = int64_t{a.wi} + 2 * int64_t{a.pw};
    if(rowReach > INT_LIMIT || colReach > INT_LIMIT || paddedH > INT_LIMIT || paddedW > INT_LIMIT)
    {
        return false;
    }
    // Offsets inside one plane and plane counts are 32-bit in the kernel.
    return int64_t{a.hi} * a.wi <= INT_LIMIT && int64_t{a.ho} * a.wo <= INT_LIMIT
           && int64_t{a.n} * a.c <= INT_LIMIT;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_depthwise_generic::detail

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
