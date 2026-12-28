// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_dispatcher.hpp"

namespace ck_tile {

// What the MLA decode pipelines choose by the data types and the tile of the problem. The loops
// rely on the rest, such as the number of KV tiles in LDS, which is theirs.
struct MlaDecodeTdmBasePolicy
{
#if defined(__gfx125__)
    // of QK, as KV * Q^T, and of PV, as V * P^T
    template <typename Problem>
    using Wmma = WmmaTraits<gfx125_t,
                            typename Problem::KVDataType,
                            typename Problem::QDataType,
                            float,
                            16,
                            16,
                            32>;
#endif

    // The elements between KV rows in LDS: 16 bytes, which with rows of a multiple of 32 bytes
    // start on different banks.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetRowPadding()
    {
        return 16 / sizeof(typename Problem::KVDataType);
    }
};

struct MlaDecodePipelineTdmPolicy : MlaDecodeTdmBasePolicy
{
    // Operands are read this many steps ahead. Of 64 rows a step is four WMMAs, which covers the
    // latency with fewer operands in registers.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetReadAhead()
    {
        return Problem::Shape::kM0 == 64 ? 4 : 6;
    }
};

struct MlaDecodePipelineTdmTallPolicy : MlaDecodeTdmBasePolicy
{
    // Operands are read this many steps ahead, of two WMMAs in QK and eight in PV.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetKReadAhead()
    {
        return 8;
    }
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetVReadAhead()
    {
        return 3;
    }
};

} // namespace ck_tile
