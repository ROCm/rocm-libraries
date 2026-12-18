// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngineFiles.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"
#include "engines/jitkc/conv/igemm/JitkcConvIgemm.hpp"
#include "engines/jitkc/conv/igemm/JitkcConvIgemmPlan.hpp"

/**
 * @file JitkcConvIgemm.cpp
 * @brief jitkc:conv_igemm_fwd and jitkc:conv_igemm_bwd: the implicit-GEMM convolution forward and
 *        backward data (src/engines/jitkc/conv/igemm/kernels/conv_igemm), a port of the hip kernel provider's
 *        CONV_IGEMM_FWD / CONV_IGEMM_BWD unsplit core on MFMA, WMMA and FMA. JIT only; the
 *        descriptors come from `jitkc hipdnn` at build time (conv_igemm/hkp_engine.cmake).
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

namespace
{

bool packedAs(const Strides& strides,
              const std::array<int64_t, TENSOR_DIMS>& dims,
              const Strides& want)
{
    for(size_t axis = 0; axis < TENSOR_DIMS; ++axis)
    {
        if(dims.at(axis) > 1 && strides.at(axis) != want.at(axis))
        {
            return false;
        }
    }
    return true;
}

} // namespace

bool packedChannelsLast(const Strides& strides, const std::array<int64_t, TENSOR_DIMS>& dims)
{
    // dims and strides in (n, c, d, h, w) order; channels-last packs them as n d h w c.
    const int64_t c = dims[1];
    const int64_t w = dims[4];
    const int64_t h = dims[3];
    const int64_t d = dims[2];
    return packedAs(strides, dims, {d * h * w * c, 1, h * w * c, w * c, c});
}

std::string igemmAdmits(const ConvProblem& problem)
{
    constexpr int64_t INT_LIMIT = std::numeric_limits<int32_t>::max();
    // Any layout and convolution mode: the plan stages what the config does not read in place
    // (JitkcConvIgemmPlan.hpp).
    for(const int64_t value : {problem.n, problem.c, problem.k, problem.groups})
    {
        if(value > INT_LIMIT)
        {
            return "a size past 32 bits";
        }
    }
    for(size_t axis = 0; axis < SPATIAL_DIMS; ++axis)
    {
        for(const int64_t value : {problem.in.at(axis),
                                   problem.out.at(axis),
                                   problem.filter.at(axis),
                                   problem.prePadding.at(axis),
                                   problem.stride.at(axis),
                                   problem.dilation.at(axis)})
        {
            if(value > INT_LIMIT)
            {
                return "an extent, padding, stride or dilation past 32 bits";
            }
        }
    }
    return {};
}

double igemmScore(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    // Out of the box: matrix-core tiles before FMA, larger tiles first (the original's declared
    // order); autotune ranks the rest.
    const auto atom = kernel.tryGetMetadata("atom");
    const auto* name = atom.has_value() ? std::get_if<std::string>(&*atom) : nullptr;
    const bool fma = name == nullptr || *name == "fma";
    const auto intOf = [&kernel](const char* field) {
        const auto value = kernel.tryGetMetadata(field);
        const auto* v = value.has_value() ? std::get_if<int64_t>(&*value) : nullptr;
        return v != nullptr ? *v : int64_t{0};
    };
    const double area = static_cast<double>(intOf("bm") * intOf("bn")) / (256.0 * 256.0);
    return (fma ? 1.0 : 2.0) + area;
}

namespace
{

using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;

struct IgemmCommon
{
    static std::string admits(const ConvProblem& problem, const MatchContext& /*context*/)
    {
        return igemmAdmits(problem);
    }

    static double score(const ConvProblem& /*problem*/,
                        const MatchContext& /*context*/,
                        const KernelDefinition& kernel)
    {
        return igemmScore(kernel);
    }

    /// The UKD's kernel told the device's XCD count (the xcd configs' block order), with the
    /// staging and split-K launches around it (igemmPlan).
    static ConvPlan plan(const ConvProblem& problem,
                         const MatchContext& context,
                         const KernelDefinition& kernel)
    {
        std::string why;
        auto result = igemmPlan(problem, context, kernel, &why);
        if(result.launches.empty())
        {
            HIPDNN_PLUGIN_LOG_INFO("jitkc:conv_igemm declined " << kernel.name << ": " << why);
        }
        return result;
    }
};

struct IgemmFwd : IgemmCommon
{
    static constexpr std::string_view ENGINE = "jitkc:conv_igemm_fwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_igemm_fwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::FORWARD;
    static constexpr auto ORDER_AFTER = OTHER_FORWARD_CONV_ENGINES;
    /// A fused pointwise chain on the f32 accumulators, at the kernel's hook "y" on
    /// (n, k, z, p, q), i64 (the shared default).
    static constexpr bool FUSION = true;
};

/// Backward data: stride-phase GEMMs reading the K T R S C/g filter in place.
struct IgemmBwd : IgemmCommon
{
    static constexpr std::string_view ENGINE = "jitkc:conv_igemm_bwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_igemm_bwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_DATA;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_DATA_CONV_ENGINES;
};

} // namespace

std::vector<EngineEntry> enginesOfIgemm()
{
    return {engineEntry<IgemmFwd>(), engineEntry<IgemmBwd>()};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
