// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocblaslt.h"

// RocRollerSelectedTile, the kernel match and the walk, in headers that depend
// on nothing GPU-side so they can be unit-tested GPU-free.
#include "rocroller_kernel_select.hpp"

#include <hip/hip_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstring>
#include <vector>

// RocRollerGemmKernel::exceedsBufferAddressingLimit: one buffer descriptor
// per tensor, whose 32-bit byte count wraps at 4 GiB. Bits per element match
// DataTypeInfo for the types rocRoller is handed; an unknown type is 0 bits
// and does not trip the limit.
inline bool rocRollerOperandExceeds4GiB(hipDataType typeA,
                                        hipDataType typeB,
                                        hipDataType typeC,
                                        hipDataType typeD,
                                        size_t      m,
                                        size_t      n,
                                        size_t      k)
{
    constexpr size_t maxBufferBytes = size_t(1) << 32;
    auto             bits           = [](hipDataType type) -> size_t {
        switch(type)
        {
        case HIP_R_4F_E2M1:
            return 4;
        case HIP_R_6F_E2M3:
        case HIP_R_6F_E3M2:
            return 6;
        case HIP_R_8F_E4M3:
        case HIP_R_8F_E5M2:
            return 8;
        case HIP_R_16F:
        case HIP_R_16BF:
            return 16;
        case HIP_R_32F:
            return 32;
        case HIP_R_64F:
            return 64;
        default:
            return 0;
        }
    };
    auto bytesOf = [&](size_t elems, hipDataType type) { return (elems * bits(type) + 7u) / 8u; };
    return bytesOf(m * k, typeA) >= maxBufferBytes || bytesOf(k * n, typeB) >= maxBufferBytes
           || bytesOf(m * n, typeC) >= maxBufferBytes || bytesOf(m * n, typeD) >= maxBufferBytes;
}

// problemKeptForSelection copies a host scalar of this width into the kept
// problem's own storage.
inline bool keptForSelectionOwnsScalar(const void* src, size_t scalarBytes)
{
    return src != nullptr && scalarBytes <= sizeof(RocblasltContractionProblem::alpha_owned);
}

// Copy of the problem the object API reads again at heuristic time. Host
// scalars are copied for scalarBytes. Buffer pointers become sentinels.
// Inline, and the caller passes the scalar width, so this header does not
// include auxiliary.hpp and the test does not need an exported symbol.
// An owned alpha or beta points into the returned object, which a copy or a
// move leaves behind. Store it as RocRollerSelectionProblem.
inline RocblasltContractionProblem
    problemKeptForSelection(const RocblasltContractionProblem& problem, size_t scalarBytes)
{
    RocblasltContractionProblem kept = problem;
    auto own = [&](const void* src, std::array<int8_t, 16>& storage) -> const void* {
        if(!keptForSelectionOwnsScalar(src, scalarBytes))
            return src;
        std::memcpy(storage.data(), src, scalarBytes);
        return storage.data();
    };
    kept.alpha = own(problem.alpha, kept.alpha_owned);
    kept.beta  = own(problem.beta, kept.beta_owned);

    static const char biasPresent = 1;
    static const char sentinelA   = 2;
    static const char sentinelB   = 3;
    kept.bias = problem.bias ? static_cast<const void*>(&biasPresent) : nullptr;
    auto mark = [](const void* p, const char* token) -> const void* {
        return p ? static_cast<const void*>(token) : nullptr;
    };
    kept.A = mark(problem.A, &sentinelA);
    kept.B = mark(problem.B, &sentinelB);
    if(problem.C && problem.D && problem.C == problem.D)
    {
        kept.C = const_cast<char*>(&sentinelA);
        kept.D = const_cast<char*>(&sentinelA);
    }
    else
    {
        kept.C = const_cast<char*>(problem.C ? &sentinelA : nullptr);
        kept.D = const_cast<char*>(problem.D ? &sentinelB : nullptr);
    }
    kept.E             = const_cast<char*>(problem.E ? &sentinelA : nullptr);
    kept.scaleA        = mark(problem.scaleA, &sentinelA);
    kept.scaleB        = mark(problem.scaleB, &sentinelB);
    kept.scaleC        = mark(problem.scaleC, &sentinelA);
    kept.scaleD        = mark(problem.scaleD, &sentinelB);
    kept.scaleE        = mark(problem.scaleE, &sentinelA);
    kept.scaleAlphaVec = mark(problem.scaleAlphaVec, &sentinelA);
    kept.amaxD         = const_cast<char*>(problem.amaxD ? &sentinelA : nullptr);
    kept.dPeer         = const_cast<char*>(problem.dPeer ? &sentinelB : nullptr);
    kept.batch_A       = nullptr;
    kept.batch_B       = nullptr;
    kept.batch_C       = nullptr;
    kept.batch_D       = nullptr;
    kept.batch_E       = nullptr;
    kept.workspace     = nullptr;
    kept.Synchronizer  = nullptr;
    kept.streamKFlags  = nullptr;
    kept.adaptive_launch = nullptr;
    kept.stream          = nullptr;
#if HIPBLASLT_HAS_GEMM_A2A_FUSION
    kept.fused_epilogue      = nullptr;
    kept.fused_prologue      = nullptr;
    kept.fused_a2a_peer_flag = nullptr;
#endif
    return kept;
}

// The kept problem as the object API stores it. Owned host scalars are held
// beside the problem and flagged, so a copy of this object reads its own
// scalars and no pointer has to stay where it was written.
struct RocRollerSelectionProblem
{
    RocblasltContractionProblem problem{};
    std::array<int8_t, 16>      alpha{};
    std::array<int8_t, 16>      beta{};
    bool                        alphaOwned = false;
    bool                        betaOwned  = false;

    RocblasltContractionProblem get() const
    {
        RocblasltContractionProblem p = problem;
        if(alphaOwned)
            p.alpha = alpha.data();
        if(betaOwned)
            p.beta = beta.data();
        return p;
    }
};

inline RocRollerSelectionProblem selectionProblemKeptFor(const RocblasltContractionProblem& problem,
                                                         size_t scalarBytes)
{
    RocRollerSelectionProblem stored;
    stored.problem    = problemKeptForSelection(problem, scalarBytes);
    stored.alphaOwned = keptForSelectionOwnsScalar(problem.alpha, scalarBytes);
    stored.betaOwned  = keptForSelectionOwnsScalar(problem.beta, scalarBytes);
    stored.alpha      = stored.problem.alpha_owned;
    stored.beta       = stored.problem.beta_owned;
    // An owned pointer aimed into the destroyed temporary. get() restores it.
    if(stored.alphaOwned)
        stored.problem.alpha = nullptr;
    if(stored.betaOwned)
        stored.problem.beta = nullptr;
    return stored;
}

// TensileDataGemm::selectionProblem. The stored problem is the one from
// create. The tensile problem can be given a uniform-summation request after
// that, and the selector has to read the later value.
inline RocblasltContractionProblem
    selectionProblemWithUniformSummation(const RocRollerSelectionProblem& stored, bool requested)
{
    RocblasltContractionProblem p = stored.get();
    p.uniform_summation_order     = requested ? 1 : 0;
    return p;
}

// Same rejects and the same rank order as getRocRollerBestSolutions.
// Implemented by calling chooseSolutionIndexParameters for the handle's device. A problem
// with an operand of 4 GiB or more gets no tiles: rocRoller refuses it at every tile.
rocblaslt_status rankRocRollerSelectedTiles(const RocblasltContractionProblem&  prob,
                                            int                                 deviceId,
                                            const hipDeviceProp_t&              deviceProp,
                                            std::vector<RocRollerSelectedTile>& tiles);
