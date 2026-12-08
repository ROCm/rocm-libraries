// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Lightweight compile-time BIR liveness and resource estimator (no LLVM).
#pragma once

#include "desc/descriptor.h"
#include "ir/ir.h"

#include <cstdint>
#include <string>

namespace jitkc::ir
{

struct BirAnalysis
{
    uint32_t workgroupThreads = 1;
    uint32_t opCount = 0;
    uint64_t ldsBytes = 0;
    uint32_t peakLiveScalarDwords = 0;
    uint32_t peakLiveVectorDwords = 0;
    uint32_t estVgpr = 0;
    uint32_t alignedVgpr = 0;
    uint32_t estSgpr = 0;
    uint32_t barrierCount = 0;
    uint32_t loopBarrierCount = 0;
    uint32_t wmmaOps = 0;
    uint32_t fmaOps = 0;
    uint32_t globalLoadOps = 0;
    uint32_t globalStoreOps = 0;
    uint32_t ldsOps = 0;
    uint32_t estWavesPerSimd = 16;
    uint32_t estWgsPerCu = 1;

    std::string json() const;
};

BirAnalysis analyzeBir(const Kernel& k, const desc::TargetInfo& target);

} // namespace jitkc::ir
