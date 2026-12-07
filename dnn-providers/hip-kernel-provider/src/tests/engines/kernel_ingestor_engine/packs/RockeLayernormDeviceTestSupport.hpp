// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/RockeLayernormTestGraphs.hpp"

/**
 * @file RockeLayernormDeviceTestSupport.hpp
 * @brief The minimum a real-device launch test of a rocke-kind pack needs: the device as
 *        the packer names it, and locating one of this pack's 120 catalog kernels staged
 *        for it.
 *
 * Deliberately smaller than FlydslNormDeviceTestSupport.hpp: that header's
 * flydslShippedArches()/flydslShipsForThisDevice() machinery reads FlyDSL-specific CMake
 * arch-list variables (HIPKERNELPROVIDER_FLYDSL_ARCHS_*) this rocke-kind pack has no
 * equivalent of, and is itself gated on HIPDNN_ENGINE_FLYDSL. A rocke pack instead ships
 * through the ordinary KDP/kpack pipeline (descriptor-packaging/tools/hkp_pack.py), with
 * no per-op CMake arch table to consult, so "did this build ship it" collapses to "is a
 * matching kernel staged" -- findStagedRockeLayernormKernel() below answers that directly.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing
{

/// The current device, with the arch stripped of its feature suffix (hipGetDeviceProperties
/// reports e.g. "gfx950:sramecc+:xnack-"; the packer names shards with the bare arch).
inline hipdnn_plugin_sdk::ingestor::DeviceProperties rockeLayernormDeviceProperties()
{
    auto properties = currentDeviceProperties();
    const auto colon = properties.gcnArchName.find(':');
    if(colon != std::string::npos)
    {
        properties.gcnArchName.resize(colon);
    }
    return properties;
}

/// A staged catalog kernel matching (dtype, block_threads, vec, fast_reduce, cheap_reduce)
/// for the current device, promoted to a KernelDefinition the dispatch handler can prepare
/// against. False when nothing staged matches -- the normal answer on a build that did not
/// pack this engine for the current arch (e.g. a CPU-only or non-gfx950 CI host).
inline bool findStagedRockeLayernormKernel(const std::string& dtype,
                                           int64_t blockThreads,
                                           int64_t vec,
                                           int64_t fastReduce,
                                           int64_t cheapReduce,
                                           hipdnn_plugin_sdk::ingestor::KernelDefinition& out,
                                           const PackSymbols& engine
                                           = ROCKE_LAYERNORM_FWD_INFERENCE,
                                           std::optional<int64_t> statsF32 = std::nullopt)
{
    const auto* staged = findLoadedSet(engine.engineName);
    if(staged == nullptr)
    {
        return false;
    }
    const auto device = rockeLayernormDeviceProperties().gcnArchName;
    for(const auto& pack : staged->packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            const auto& arches = kernel.arch.empty() ? pack.arch : kernel.arch;
            if(!device.empty() && !arches.empty()
               && std::find(arches.begin(), arches.end(), device) == arches.end())
            {
                continue;
            }
            const auto* kernelDtype
                = tryGetMetadataField<std::string>(kernel.metadata, ROCKE_LN_DTYPE_FIELD);
            const auto* kernelBlockThreads
                = tryGetMetadataField<int64_t>(kernel.metadata, ROCKE_LN_BLOCK_THREADS_FIELD);
            const auto* kernelVec
                = tryGetMetadataField<int64_t>(kernel.metadata, ROCKE_LN_VEC_FIELD);
            const auto* kernelFastReduce
                = tryGetMetadataField<int64_t>(kernel.metadata, ROCKE_LN_FAST_REDUCE_FIELD);
            const auto* kernelCheapReduce
                = tryGetMetadataField<int64_t>(kernel.metadata, ROCKE_LN_CHEAP_REDUCE_FIELD);
            const auto* kernelStatsF32
                = tryGetMetadataField<int64_t>(kernel.metadata, ROCKE_LN_STATS_F32_FIELD);
            if(statsF32.has_value() && (kernelStatsF32 == nullptr || *kernelStatsF32 != *statsF32))
            {
                continue;
            }
            if(kernelDtype == nullptr || kernelBlockThreads == nullptr || kernelVec == nullptr
               || kernelFastReduce == nullptr || kernelCheapReduce == nullptr
               || *kernelDtype != dtype || *kernelBlockThreads != blockThreads || *kernelVec != vec
               || *kernelFastReduce != fastReduce || *kernelCheapReduce != cheapReduce)
            {
                continue;
            }
            out = hipdnn_plugin_sdk::ingestor::KernelDefinition{kernel.id,
                                                                pack.id,
                                                                pack.dispatchId,
                                                                kernel.source,
                                                                kernel.metadata,
                                                                kernel.priority,
                                                                arches,
                                                                kernel.originDirectory,
                                                                kernel.name,
                                                                kernel.treeRoot,
                                                                kernel.sources,
                                                                nullptr,
                                                                nullptr};
            return true;
        }
    }
    return false;
}

/// The worst element of a comparison, and where it is: mirrors
/// FlydslNormDeviceTestSupport.hpp's worstRelativeError so both suites read the same way,
/// without pulling in that header's FlyDSL-only gate.
struct RockeLayernormWorstError
{
    double error = 0.0;
    size_t index = 0;
};

template <typename V>
RockeLayernormWorstError rockeLayernormWorstRelativeError(const std::vector<V>& actual,
                                                          const std::vector<double>& expected,
                                                          double floor)
{
    RockeLayernormWorstError worst;
    const auto count = std::min(actual.size(), expected.size());
    for(size_t i = 0; i < count; ++i)
    {
        const auto got = static_cast<double>(static_cast<float>(actual[i]));
        const double error = std::isfinite(got) ? std::abs(got - expected[i])
                                                      / std::max(std::abs(expected[i]), floor)
                                                : std::numeric_limits<double>::infinity();
        if(error > worst.error)
        {
            worst = RockeLayernormWorstError{error, i};
        }
    }
    if(actual.size() != expected.size())
    {
        worst.error = std::numeric_limits<double>::infinity();
    }
    return worst;
}

/// Records that the correctness case found no staged kernel to launch, and skips: with no
/// per-op CMake arch table to say "this build should have shipped this", the honest signal
/// a rocke pack's test can give on an unstaged arch is a skip, not a failure -- the census
/// test (TestRockeLayernormFwdInferencePacks.cpp) is what catches a build that silently
/// dropped kernels it meant to ship.
inline void reportRockeLayernormUnstaged(const std::string& what)
{
    GTEST_SKIP() << what;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
