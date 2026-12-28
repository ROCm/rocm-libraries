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
                            64 / sizeof(typename Problem::KVDataType)>;
#endif

    // The elements between KV rows in LDS: 16 bytes, which with rows of a multiple of 32 bytes
    // start on different banks.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetRowPadding()
    {
        return 16 / sizeof(typename Problem::KVDataType);
    }

    // P is this much larger than exp(score - row max), in the log2 domain. fp8: its largest value
    // is 448, which the row max gets, so that a token with all of the weight is not rounded.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr float GetPLog2()
    {
        return std::is_same_v<typename Problem::PDataType, fp8_t> ? 8.807354922f : 0.f;
    }
    // How many vector ALU instructions may be unfinished when operands are read, see
    // MlaDecodeTdmBase::ReadAhead. In fp8 tiles of 64 rows the compiler copies parts of operands
    // between the WMMAs, and with more WMMAs unfinished those copies might be too:
    // check_expert_mode_waits.py finds that.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetFreeWait()
    {
        return std::is_same_v<typename Problem::KVDataType, fp8_t> && Problem::Shape::kM0 == 64 ? 1
                                                                                                : 4;
    }
    // How far scores may exceed the row max that P is relative to, in the log2 domain: bf16 has
    // room for it, fp8 has none.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr float GetMaxLead()
    {
        return std::is_same_v<typename Problem::PDataType, fp8_t> ? 0.f : 8.f;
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
