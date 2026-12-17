// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstdint>
#include <string>

#include <hipdnn_plugin_sdk/PluginException.hpp>

/**
 * @file Gfx950AttentionDenseGeometry.hpp
 * @brief The tile rules and launch geometry gfx950 attention_dense restates from its
 *        Python builder.
 *
 * A rocKE kernel is launched from Python; an ingestor engine relaunches the same binary
 * from C++. The engine must recompute what the Python launch path computes identically:
 * nothing compares the two halves, and a mismatch does not fault -- the kernel computes
 * something else.
 *
 * Header-only and dependency-light on purpose: pure functions of a candidate's KMD tile
 * and the graph's dimensions, testable with no HIP context and nothing to mock.
 *
 * block_m is a per-candidate KMD field here, not the module constant the gfx942 twin
 * uses. The catalog ships more than one, so the engine passes the selected candidate's
 * own completed value; a binary launched with another candidate's block_m runs the wrong
 * number of lanes over the wrong number of query blocks. `block_n` changes which graphs a
 * candidate can serve (Skv % block_n) but not the launch, so it is an applicability
 * input, not a launch parameter.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

/// Lanes per wave64 wave, and the divisor in `num_waves = block_m // 32`.
inline constexpr int64_t GFX950_WAVE_LANES = 64;
inline constexpr int64_t GFX950_ROWS_PER_WAVE = 32;

/// The two query tiles gfx950 builds: the block_m values of DENSE_TILE_GEOMETRIES, which
/// gfx950's `supports()` admits and nothing else.
inline constexpr int64_t GFX950_ATTENTION_DENSE_BLOCK_M_SMALL = 128;
inline constexpr int64_t GFX950_ATTENTION_DENSE_BLOCK_M_LARGE = 256;

/// The key tile granularity: `block_n` is a positive multiple of 32
/// (AttentionDenseSpec.__post_init__).
inline constexpr int64_t GFX950_ATTENTION_DENSE_BLOCK_N_QUANTUM = 32;

/// gfx950 LDS per workgroup (ArchTarget("gfx950").lds_capacity_bytes).
inline constexpr int64_t GFX950_LDS_CAPACITY_BYTES = 163840;

/**
 * @brief Static LDS the non-persistent body allocates for one (head_size, block_n).
 *
 * Restates the K/V slabs of build_attention_dense at the layout every shipped variant is
 * built with -- _NBUF = 2 buffers, K pad 8 (per row at D128, per packed row-group at
 * D64), V pad 32 at D128 and none at D64, 2-byte elements:
 *
 *     D128: K [2, BN, 128 + 8] + V [2, BN, 128 + 32]      = 1184 * BN bytes
 *     D64:  K [2, BN / 2, 2 * 64 + 8] + V [2, BN, 64]     =  528 * BN bytes
 *
 * block_m does not enter it. Returns 0 for any other head size; callers have already
 * required 64 or 128.
 */
inline int64_t gfx950AttentionDenseStaticLdsBytes(int64_t headSize, int64_t blockN)
{
    constexpr int64_t BUFFERS = 2;
    constexpr int64_t ELEMENT_BYTES = 2;
    constexpr int64_t K_PAD = 8;
    constexpr int64_t V_PAD = 32;
    if(headSize == 128)
    {
        return BUFFERS * blockN * ((headSize + K_PAD) + (headSize + V_PAD)) * ELEMENT_BYTES;
    }
    if(headSize == 64)
    {
        constexpr int64_t ROWS_PER_GROUP = 2;
        const int64_t kBytes
            = BUFFERS * (blockN / ROWS_PER_GROUP) * (ROWS_PER_GROUP * headSize + K_PAD);
        const int64_t vBytes = BUFFERS * blockN * headSize;
        return (kBytes + vBytes) * ELEMENT_BYTES;
    }
    return 0;
}

/**
 * @brief Is (blockM, blockN) a tile the gfx950 dense kernel is built with at @p headSize?
 *
 * The conjunction of every tile rule the Python enforces, plus the LDS budget the
 * lowering enforces:
 *   - head_size in {64, 128}                        (spec __post_init__)
 *   - block_m in {128, 256}                         (gfx950 supports())
 *   - block_n > 0 and block_n % 32 == 0             (spec __post_init__)
 *   - block_m % block_n == 0                        (check_dense_spec_preflight)
 *   - block_n % (block_m / 32) == 0, i.e. num_waves (gfx950 supports())
 *   - static LDS fits GFX950_LDS_CAPACITY_BYTES     (excludes D128 block_n 256, which
 *                                                    passes every check above)
 *
 * Total over every int64 triple: the membership and sign tests run before any modulo,
 * so no divisor reaching one is zero or negative, and block_n is at most 256 by the
 * time it is multiplied. Anything that divides by a candidate's tile must ask this first.
 */
inline bool isSupportedGfx950AttentionDenseTile(int64_t headSize, int64_t blockM, int64_t blockN)
{
    if(headSize != 64 && headSize != 128)
    {
        return false;
    }
    if(blockM != GFX950_ATTENTION_DENSE_BLOCK_M_SMALL
       && blockM != GFX950_ATTENTION_DENSE_BLOCK_M_LARGE)
    {
        return false;
    }
    if(blockN <= 0 || blockN % GFX950_ATTENTION_DENSE_BLOCK_N_QUANTUM != 0)
    {
        return false;
    }
    const int64_t numWaves = blockM / GFX950_ROWS_PER_WAVE;
    if(blockM % blockN != 0 || blockN % numWaves != 0)
    {
        return false;
    }
    return gfx950AttentionDenseStaticLdsBytes(headSize, blockN) <= GFX950_LDS_CAPACITY_BYTES;
}

/// The grid and block a variant must launch with.
struct Gfx950AttentionDenseGeometry
{
    unsigned gridX = 0;
    unsigned gridY = 0;
    unsigned gridZ = 0;
    unsigned blockX = 0;

    friend bool operator==(const Gfx950AttentionDenseGeometry& a,
                           const Gfx950AttentionDenseGeometry& b)
    {
        return a.gridX == b.gridX && a.gridY == b.gridY && a.gridZ == b.gridZ
               && a.blockX == b.blockX;
    }
};

/**
 * @brief The launch geometry for one selected candidate over one graph.
 *
 * Mirrors `attention_dense_grid` for the qb_minor decode (`NonpersistQbMinor.grid`) at
 * kv_segments 1, the only value a gfx950 variant is built at, so the decode's x extent is not
 * multiplied:
 *
 *     nqb = (spec.seqlen_q + spec.block_m - 1) // spec.block_m      # _spec_nqb
 *     return (nqb, spec.num_query_heads, spec.batch)
 *
 * and `attention_dense_block`, `(spec.num_waves * 64, 1, 1)`. The block is the same at every
 * block order. The causal `_btmin` twins launch the bt_hkv_minor grid, (batch, Hq, nqb), which
 * AttentionDensePersistent.hpp gridDims sizes: this function supplies their block and
 * validates their block_m, but its own grid is the qb_minor one only.
 *
 * @p blockM is the selected candidate's own completed `block_m`; @p seqLenQ,
 * @p numQueryHeads and @p batch are the graph's, since the binary takes its shape at
 * runtime and its metadata carries only canonical build inputs.
 *
 * Every shipped variant is non-persistent; the Python's persistent grid,
 * `(spec.num_persistent, 1, 1)`, has no counterpart in this catalog.
 *
 * Throws instead of returning a degenerate grid: an empty or negative launch returns
 * cleanly having written nothing, and prepare() is the last place a named failure is
 * cheap. A block_m gfx950 does not build is refused before it divides anything.
 *
 * @param kernelName Only for the diagnostic, so a failure names the descriptor.
 */
inline Gfx950AttentionDenseGeometry gfx950AttentionDenseGeometry(int64_t blockM,
                                                                 int64_t seqLenQ,
                                                                 int64_t numQueryHeads,
                                                                 int64_t batch,
                                                                 const std::string& kernelName)
{
    if(blockM != GFX950_ATTENTION_DENSE_BLOCK_M_SMALL
       && blockM != GFX950_ATTENTION_DENSE_BLOCK_M_LARGE)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "gfx950 attention_dense: kernel '" + kernelName + "' declares block_m "
                + std::to_string(blockM) + ", which gfx950 does not build");
    }

    if(seqLenQ <= 0 || numQueryHeads <= 0 || batch <= 0)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "gfx950 attention_dense: kernel '" + kernelName
                + "' cannot launch over a graph with a non-positive extent: seqlen_q "
                + std::to_string(seqLenQ) + ", num_query_heads " + std::to_string(numQueryHeads)
                + ", batch " + std::to_string(batch));
    }

    Gfx950AttentionDenseGeometry geometry;
    // The same expression the Python evaluates: 256 lanes at block_m 128, 512 at 256.
    geometry.blockX = static_cast<unsigned>(blockM / GFX950_ROWS_PER_WAVE * GFX950_WAVE_LANES);
    // CEIL, as the Python writes it. Exact for every graph kernel_match serves
    // (Sq % block_m == 0); on any other input it keeps the partial final block.
    geometry.gridX = static_cast<unsigned>((seqLenQ + blockM - 1) / blockM);
    geometry.gridY = static_cast<unsigned>(numQueryHeads);
    geometry.gridZ = static_cast<unsigned>(batch);
    return geometry;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine
