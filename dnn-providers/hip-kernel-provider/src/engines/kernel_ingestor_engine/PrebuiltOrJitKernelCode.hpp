// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <vector>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"

#if defined(HIPDNN_ENGINE_JITKC)
#include "engines/kernel_ingestor_engine/JitkcKernelCode.hpp"
#endif

/**
 * @file PrebuiltOrJitKernelCode.hpp
 * @brief One launch's code for a native pack whose kernels also have a jitkc port.
 *
 * A pack that marshals its own argument list loads a prebuilt kernel through
 * buildIngestorKernelCode. A `jitkc` engine that shares the pack's matchers, score and
 * dispatch names the same kernels as `jitkc` sources instead: the port keeps the prebuilt
 * kernel's symbol and argument list, so the pack's launch serves both. prebuiltOrJitKernelCode
 * compiles a `jitkc` launch for the plan's device (in a build with jitkc) and loads
 * every other kind as buildIngestorKernelCode does.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

/// For a pack whose kernels may be compiled from source.
inline IngestorKernelCode prebuiltOrJitKernelCode(
    const compilation::IKernelCompiler& compiler,
    const compilation::KpackKernelLoader& kpackLoader,
    const hipdnn_plugin_sdk::ingestor::MatchContext& context,
    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
    const compilation::KernelCompileOptions& options,
    const std::vector<hipdnn_plugin_sdk::ingestor::KernelArgument>& signature)
{
#if defined(HIPDNN_ENGINE_JITKC)
    if(auto code = compileJitkcForSignature(context, kernel, signature))
    {
        return std::move(*code);
    }
#endif
    return buildIngestorKernelCode(compiler, kpackLoader, context, kernel, options, signature);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
