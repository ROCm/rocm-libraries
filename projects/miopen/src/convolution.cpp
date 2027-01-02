// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <miopen/convolution.hpp>

#include <miopen/any_solver.hpp>
#include <miopen/config.h>
#include <miopen/env.hpp>
#include <miopen/errors.hpp>
#include <miopen/find_controls.hpp>
#include <miopen/handle.hpp>
#include <miopen/invoke_params.hpp>
#include <miopen/logger.hpp>
#include <miopen/miopen.h>
#include <miopen/mlo_internal.hpp>
#include <miopen/conv/solvers.hpp>
#include <miopen/tensor.hpp>
#include <miopen/tensor_layout.hpp>
#include <miopen/algorithm.hpp>
#include <miopen/conv/solver_finders.hpp>
#include <miopen/solver/gemm_common.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <ostream>
#include <ranges>
#include <tuple>

MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_DEBUG_CONV_DIRECT)
MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_DEBUG_CONV_IMPLICIT_GEMM)
MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_DEBUG_CONV_WINOGRAD)
MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_DEBUG_CONV_GEMM)
MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_DEBUG_CONV_FFT)
MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_DEBUG_FORCE_IMMED_MODE_FALLBACK)

namespace miopen {

namespace {

std::size_t GetMaxWorkSpaceSize(const std::vector<std::pair<std::string, std::size_t>>& values)
{
    std::size_t sz = 0;
    for(const auto& pr : values)
    {
        if(sz < pr.second)
        {
            MIOPEN_LOG_I2(sz << " < " << pr.second);
            sz = pr.second;
        }
    }
    return sz;
}

// The largest workspace a caller that sizes its buffer from the workspace query can expect to
// allocate right now: a share of the device memory free at query time, or 0 when that cannot be
// read. Read uncached, so it tracks allocations made since the handle was created.
[[maybe_unused]] std::size_t FreeMemoryWorkspaceBudget(const miopen::ExecutionContext& ctx)
{
    return static_cast<std::size_t>(ctx.GetStream().GetAvailableMemory() * UsableMemoryFraction);
}

// Whether `solver`'s workspace `size` is over `budget`; logs the solver when it is.
[[maybe_unused]] bool
ExceedsWorkspaceBudget(const std::string& solver, std::size_t size, std::size_t budget)
{
    if(size <= budget)
        return false;
    MIOPEN_LOG_I2(solver << ": " << size << " exceeds the workspace budget " << budget);
    return true;
}

[[maybe_unused]] bool IsDilated(const conv::ProblemDescription& problem)
{
    return miopen::any_of(problem.GetConv().GetConvDilations(), [](auto v) { return v > 1; });
}

// Whether a solver other than GEMM and the naive reference solvers could serve `problem`: one
// that Find would consider (allowed by MIOPEN_DEBUG_FIND_ONLY_SOLVER, its algorithm enabled,
// dynamic when only dynamic solutions are wanted) and that is applicable.
[[maybe_unused]] bool HasNonNaiveAlternativeToGemm(const miopen::ExecutionContext& ctx,
                                                   const conv::ProblemDescription& problem)
{
    const auto find_only = GetEnvFindOnlySolver();
    for(const auto& id : solver::GetSolversByPrimitive(solver::Primitive::Convolution))
    {
        const auto algo = id.GetAlgo();
        if(algo == miopenConvolutionAlgoGEMM || conv::IsAlgorithmDisabled(algo, problem))
            continue;
        const auto name = id.ToString();
        if(name.find("Naive") != std::string::npos)
            continue;
        if(find_only && std::ranges::find(*find_only, id) == find_only->end())
            continue;
        const auto& solver = id.GetSolver();
        if(solver.IsEmpty() || (ctx.use_dynamic_solutions_only && !solver.IsDynamic()) ||
           !solver.IsApplicable(ctx, problem))
            continue;
        MIOPEN_LOG_I2(name << " applies, so no dilated GEMM workspace is reported");
        return true;
    }
    return false;
}

std::size_t GetWorkSpaceSizeGEMM(const miopen::ExecutionContext& ctx,
                                 const conv::ProblemDescription& problem)
{
#if MIOPEN_USE_GEMM
    if(env::disabled(MIOPEN_DEBUG_CONV_GEMM) ||
       !solver::conv::gemm::IsArchitectureQualified(ctx.GetStream()))
        return 0;

    auto sizes = AllGemmWorkspaceSize(ctx, problem);
    // Dilated GEMM workspace is reported only where GEMM is the alternative to the naive solvers,
    // and only within the free-memory budget. Where another solver applies, a reported GEMM
    // workspace makes Find benchmark GEMM as well, which costs seconds on large shapes; and
    // reporting it unconditionally made callers that allocate the reported size run out of memory
    // on large diffusion shapes (~120 GB, see #6974). Other solvers keep their previous limits.
    if(IsDilated(problem) && miopen::any_of(sizes, [](const auto& pr) { return pr.second > 0; }))
    {
        if(HasNonNaiveAlternativeToGemm(ctx, problem))
            return 0;
        const auto budget = FreeMemoryWorkspaceBudget(ctx);
        std::erase_if(sizes, [budget](const auto& pr) {
            return ExceedsWorkspaceBudget(pr.first, pr.second, budget);
        });
    }
    return GetMaxWorkSpaceSize(sizes);
#else
    std::ignore = ctx;
    std::ignore = problem;
    return 0;
#endif
}

std::size_t GetWorkSpaceSizeImplicitGemm(const miopen::ExecutionContext& ctx,
                                         const conv::ProblemDescription& problem)
{
    if(env::disabled(MIOPEN_DEBUG_CONV_IMPLICIT_GEMM))
        return 0;
    return GetMaxWorkSpaceSize(FindAllImplicitGemmWorkspaceSizes(ctx, problem));
}

std::size_t GetWorkSpaceSizeDirect(const miopen::ExecutionContext& ctx,
                                   const conv::ProblemDescription& problem)
{
    if(env::disabled(MIOPEN_DEBUG_CONV_DIRECT))
        return 0;
    return GetMaxWorkSpaceSize(AllDirectForwardBackwardDataWorkspaceSize(ctx, problem));
}

std::size_t GetWorkSpaceSizeFFT(const miopen::ExecutionContext& ctx,
                                const conv::ProblemDescription& problem)
{
    if(env::disabled(MIOPEN_DEBUG_CONV_FFT))
        return 0;
    return GetMaxWorkSpaceSize(AllFFTForwardBackwardDataWorkspaceSize(ctx, problem));
}

std::size_t GetWorkSpaceSizeWinograd(const miopen::ExecutionContext& ctx,
                                     const conv::ProblemDescription& problem)
{
    if(env::disabled(MIOPEN_DEBUG_CONV_WINOGRAD))
        return 0;
    return GetMaxWorkSpaceSize(FindAllWinogradWorkspaceSizes(ctx, problem));
}

std::size_t GetWorkSpaceSizeDirectWrW(const miopen::ExecutionContext& ctx,
                                      const conv::ProblemDescription& problem)
{
    if(env::disabled(MIOPEN_DEBUG_CONV_DIRECT))
        return 0;
    return GetMaxWorkSpaceSize(AllDirectBwdWrW2DWorkspaceSize(ctx, problem));
}

std::size_t GetWorkSpaceSizeWinogradWrW(const miopen::ExecutionContext& ctx,
                                        const conv::ProblemDescription& problem)
{
    if(env::disabled(MIOPEN_DEBUG_CONV_WINOGRAD))
        return 0;
    return GetMaxWorkSpaceSize(FindWinogradWrWWorkspaceSizes(ctx, problem));
}

std::size_t GetWorkSpaceSizeImplicitGemmWrW(const miopen::ExecutionContext& ctx,
                                            const conv::ProblemDescription& problem)
{
    if(env::disabled(MIOPEN_DEBUG_CONV_IMPLICIT_GEMM))
        return 0;
    return GetMaxWorkSpaceSize(FindImplicitGemmWrWWorkspaceSizes(ctx, problem));
}

} // namespace

ConvolutionDescriptor::ConvolutionDescriptor(std::size_t spatial_dim,
                                             miopenConvolutionMode_t c_mode,
                                             miopenPaddingMode_t p_mode,
                                             const std::vector<int>& p_pads,
                                             const std::vector<int>& p_strides,
                                             const std::vector<int>& p_dilations,
                                             const std::vector<int>& p_trans_output_pads,
                                             int p_group_count,
                                             float p_lowp_quant)
    : spatialDim(spatial_dim),
      mode(c_mode),
      paddingMode(p_mode),
      pads(p_pads),
      strides(p_strides),
      dilations(p_dilations),
      trans_output_pads(p_trans_output_pads),
      group_count(p_group_count),
      lowp_quant(p_lowp_quant)
{
    if(pads.size() != spatial_dim || strides.size() != spatial_dim ||
       dilations.size() != spatial_dim || trans_output_pads.size() != spatial_dim ||
       miopen::any_of(pads, [](auto v) { return v < 0; }) ||
       miopen::any_of(strides, [](auto v) { return v < 1; }) ||
       miopen::any_of(dilations, [](auto v) { return v < 1; }))
    {
        MIOPEN_THROW(miopenStatusBadParm,
                     "Invalid parameters, check usage. MIOPEN expects padding "
                     ">= 0, stride >= 1, dilation >= 1 and the same dilation "
                     "factor for horizontal and vertical direction");
    }
    if(!(mode == miopenConvolution || mode == miopenTranspose))
    {
        if(mode == miopenGroupConv || mode == miopenDepthwise)
        {
            mode = miopenConvolution;
        }
        else
        {
            MIOPEN_THROW(miopenStatusBadParm, "Convolution mode not supported");
        }
    }
    if(!(paddingMode == miopenPaddingSame || paddingMode == miopenPaddingValid ||
         paddingMode == miopenPaddingDefault))
    {
        MIOPEN_THROW(miopenStatusBadParm, "Padding mode not supported");
    }
}

ConvolutionDescriptor::ConvolutionDescriptor(const std::vector<int>& p_pads,
                                             const std::vector<int>& p_strides,
                                             const std::vector<int>& p_dilations,
                                             const std::vector<int>& p_trans_output_pads,
                                             int p_group_count,
                                             float p_lowp_quant)
    : ConvolutionDescriptor{p_pads.size(),
                            miopenConvolution,
                            miopenPaddingDefault,
                            p_pads,
                            p_strides,
                            p_dilations,
                            p_trans_output_pads,
                            p_group_count,
                            p_lowp_quant}
{
}

std::size_t ConvolutionDescriptor::GetSpatialDimension() const { return spatialDim; }

const std::vector<int>& ConvolutionDescriptor::GetConvPads() const { return pads; }

const std::vector<int>& ConvolutionDescriptor::GetConvStrides() const { return strides; }

const std::vector<int>& ConvolutionDescriptor::GetConvDilations() const { return dilations; }

const std::vector<int>& ConvolutionDescriptor::GetTransposeConvPads() const
{
    return trans_output_pads;
}

int ConvolutionDescriptor::GetGroupCount() const { return group_count; }

TensorDescriptor
ConvolutionDescriptor::GetForwardOutputTensorWithLayout(const TensorDescriptor& xDesc,
                                                        const TensorDescriptor& wDesc,
                                                        const std::string& yLayout,
                                                        miopenDataType_t yType) const
{
    const std::size_t spatial_dim = GetSpatialDimension();

    assert(xDesc.GetLengths().size() == spatial_dim + 2);
    assert(wDesc.GetLengths().size() == spatial_dim + 2);

    if(xDesc.GetType() != wDesc.GetType())
    {
        MIOPEN_THROW(miopenStatusBadParm, "Types do not match for the filter");
    }

    std::size_t in_n, in_c;
    std::tie(in_n, in_c) = miopen::tie_pick<0, 1>{}(xDesc.GetLengths());

    auto in_spatial = xDesc.GetLengths() | std::views::drop(2) | std::views::take(spatial_dim);

    std::size_t wei_k, wei_c;
    std::tie(wei_k, wei_c) = miopen::tie_pick<0, 1>{}(wDesc.GetLengths());

    auto wei_spatial = wDesc.GetLengths() | std::views::drop(2) | std::views::take(spatial_dim);

    if(wDesc.GetLayout_str() == "CHWNc")
    {
        std::tie(wei_k, wei_c) = miopen::tie_pick<3, 0>{}(wDesc.GetLengths());
        wei_spatial = wDesc.GetLengths() | std::views::drop(1) | std::views::take(spatial_dim);
    }

    if(mode == miopenConvolution)
    {
        // for depthwise conv wei_c must be 1 while group_count must be wei_c
        if((group_count == 1 && in_c != wei_c) ||
           (group_count > 1 && (in_c % wei_c != 0 || wei_k % (in_c / wei_c) != 0)))
        {
            MIOPEN_THROW(miopenStatusBadParm, "Channels do not match for the filter");
        }
    }
    else if(mode == miopenTranspose)
    {
        if(in_c != wei_k || (group_count > 1 && (wei_k % group_count != 0)))
        {
            MIOPEN_THROW(miopenStatusBadParm, "Channels do not match for the filter");
        }

        const auto& pads_    = GetTransposeConvPads();
        const auto& strides_ = GetConvStrides();
        auto zip_            = std::views::iota(std::size_t(0), pads_.size()) |
                    std::views::transform(
                        [&](std::size_t i) { return std::make_tuple(pads_[i], strides_[i]); });

        if(std::ranges::any_of(zip_, [](auto v) {
               auto [trans_conv_pad, stride] = v;
               return trans_conv_pad >= stride;
           }))
        {
            MIOPEN_THROW(miopenStatusBadParm,
                         "Output shape doesn't match due to invalid output padding");
        }
    }

    std::size_t out_c = 0;
    std::vector<std::size_t> out_lens(spatial_dim + 2);

    auto out_spatial = out_lens | std::views::drop(2) | std::views::take(spatial_dim);

    if(paddingMode == miopenPaddingSame && mode == miopenConvolution &&
       miopen::all_of(GetConvDilations(), [](auto v) { return v == 1; }))
    {
        out_c = wei_k;

        for(int i = 0; i < spatial_dim; ++i)
        {
            out_spatial[i] = miopen::integer_division_ceil(in_spatial[i], GetConvStrides()[i]);
        }
    }
    else if(paddingMode == miopenPaddingValid && mode == miopenConvolution &&
            miopen::all_of(GetConvDilations(), [](auto v) { return v == 1; }))
    {
        out_c = wei_k;

        for(int i = 0; i < spatial_dim; ++i)
        {
            out_spatial[i] = miopen::integer_division_ceil(
                std::ptrdiff_t(in_spatial[i]) - wei_spatial[i] + 1, GetConvStrides()[i]);
        }
    }
    else if(paddingMode == miopenPaddingDefault || paddingMode == miopenPaddingSame ||
            paddingMode == miopenPaddingValid)
    {
        if(mode == miopenTranspose)
        {
            out_c = wei_c * group_count;

            for(int i = 0; i < spatial_dim; ++i)
            {
                out_spatial[i] = std::max<std::ptrdiff_t>(
                    1,
                    GetConvStrides()[i] * (std::ptrdiff_t(in_spatial[i]) - 1) + 1 +
                        GetConvDilations()[i] * (std::ptrdiff_t(wei_spatial[i]) - 1) -
                        2 * static_cast<std::ptrdiff_t>(GetConvPads()[i]) +
                        GetTransposeConvPads()[i]);
            }
        }
        else
        {
            out_c = wei_k / wDesc.GetVectorLength();

            for(int i = 0; i < spatial_dim; ++i)
            {
                out_spatial[i] = std::max<std::ptrdiff_t>(
                    1,
                    (ptrdiff_t(in_spatial[i]) -
                     (1 + GetConvDilations()[i] * (std::ptrdiff_t(wei_spatial[i]) - 1)) +
                     2 * static_cast<std::ptrdiff_t>(GetConvPads()[i])) /
                            GetConvStrides()[i] +
                        1);
            }
        }
    }
    else
        MIOPEN_THROW(miopenStatusInvalidValue, "Invalid Padding Mode!");

    out_lens[0] = in_n;
    out_lens[1] = out_c;

    const std::string default_layout = tensor_layout_get_default(xDesc.GetNumDims());
    std::vector<std::size_t> out_strides;
    tensor_layout_to_strides(
        out_lens, default_layout, yLayout, xDesc.GetVectorLength(), out_strides);
    return {(xDesc.GetType() == miopenInt8
                 ? (yType)
                 : xDesc.GetType()), // TODO: This function overrides the output type with
                                     // essentially the input which is incorrect.
            TensorDescriptor::StringToLayoutType(
                yLayout, xDesc.IsVectorized(), xDesc.GetVectorLength()),
            out_lens,
            out_strides};
}

TensorDescriptor ConvolutionDescriptor::GetForwardOutputTensor(const TensorDescriptor& xDesc,
                                                               const TensorDescriptor& wDesc,
                                                               miopenDataType_t yType) const
{
    // output layout same as input
    const std::string in_layout = xDesc.GetLayout_str();
    return GetForwardOutputTensorWithLayout(xDesc, wDesc, in_layout, yType);
}

/// There is assumption that if Winograd is applicable and granularity loss is low, then there is no
/// advantage in trying other algorithms as those either slower or use more workspace. This allows
/// for some related host-side optimizations.
///
/// These optimizations are kind of cutting corners, but advantages are quite high.
bool ConvolutionDescriptor::IsWinograd3x3SupportedAndFast(
    const miopen::ExecutionContext& ctx, const conv::ProblemDescription& problem) const
{
    if(env::disabled(MIOPEN_DEBUG_CONV_WINOGRAD))
        return false;

    // Disable this performance optimization when we want to run some specific Solver.
    // Other Solvers will be skipped anyway.
    if(GetEnvFindOnlySolver())
        return false;

    // Filter out configs where 3x3 Winograd does not have high WTI.
    if(!(problem.GetOutChannels() >= 16 && problem.GetOutChannels() % 2 == 0))
        return false;

    return solver::conv::ConvBinWinograd3x3U{}.IsApplicable(ctx, problem) ||
           solver::conv::TransposedConvBinWinograd3x3U{}.IsApplicable(ctx, problem);
}

std::size_t ConvolutionDescriptor::GetWorkSpaceSize(ExecutionContext ctx,
                                                    const conv::ProblemDescription& problem) const
{
    MIOPEN_LOG_I2("");

    ctx.do_search             = false;
    ctx.disable_perfdb_access = true;

    while(findMode.IsFast(ctx) || (findMode.IsHybrid(ctx) && !findMode.IsTrustVerify(ctx)))
    {
        /// \section ffind_gwss_why_not_0
        /// Basically we can return 0 here because
        /// * (A) Find() emulated by Immediate mode does not execute kernels.
        /// * (B) We expect that applications read output of Find() and
        ///   allocate WS for Run phase as indicated there
        ///   (in miopenConvAlgoPerf_t::memory).
        ///
        /// However there are some known apps that allocate WS once
        /// (using size returned by *this* call) and then re-use
        /// the same workspace for Run phase. That is why we shall return
        /// actually required workspace here.
        auto fallback        = FallbackPath();
        const auto solutions = GetSolutions(ctx, problem, 1, &fallback);
        if(solutions.empty() || ((findMode.IsHybrid(ctx) && fallback != FallbackPath::None) &&
                                 !env::enabled(MIOPEN_DEBUG_FORCE_IMMED_MODE_FALLBACK)))
        {
            ctx.use_dynamic_solutions_only = findMode.IsDynamicHybrid(ctx);
            break; // Fall down to Normal Find.
        }
        // With perf-db access disabled, GetSolutions() reports the solver's GetWorkspaceSize().
        const auto workspace_size = solutions.front().workspace_size;
#if MIOPEN_USE_GEMM
        // The solver comes from the find-db or, in Fast mode, from the immediate-mode fallback,
        // and its workspace is recomputed above; returning it here would skip the free-memory
        // budget that GetWorkSpaceSizeGEMM applies to dilated GEMM on the path below.
        if(solutions.front().algorithm == miopenConvolutionAlgoGEMM && IsDilated(problem) &&
           ExceedsWorkspaceBudget(solver::Id{solutions.front().solution_id}.ToString(),
                                  workspace_size,
                                  FreeMemoryWorkspaceBudget(ctx)))
        {
            ctx.use_dynamic_solutions_only = findMode.IsDynamicHybrid(ctx);
            break; // Fall down to Normal Find.
        }
#endif

        MIOPEN_LOG_I(workspace_size);
        return workspace_size;
    }

    size_t workspace_size;

    if(problem.GetDirection() != conv::Direction::BackwardWeights)
    {
        if(IsWinograd3x3SupportedAndFast(ctx, problem))
        {
            ctx.use_dynamic_solutions_only = true;
            workspace_size                 = GetWorkSpaceSizeWinograd(ctx, problem);
        }
        else
        {
            workspace_size = std::max({GetWorkSpaceSizeFFT(ctx, problem),
                                       GetWorkSpaceSizeGEMM(ctx, problem),
                                       GetWorkSpaceSizeDirect(ctx, problem),
                                       GetWorkSpaceSizeImplicitGemm(ctx, problem),
                                       GetWorkSpaceSizeWinograd(ctx, problem)});
        }
    }
    else
    {
        workspace_size = std::max({GetWorkSpaceSizeGEMM(ctx, problem),
                                   GetWorkSpaceSizeDirectWrW(ctx, problem),
                                   GetWorkSpaceSizeImplicitGemmWrW(ctx, problem),
                                   GetWorkSpaceSizeWinogradWrW(ctx, problem)});
    }

    MIOPEN_LOG_I(workspace_size);
    return workspace_size;
}

void ConvolutionDescriptor::GetWorkSpaceSizeRange(ExecutionContext ctx,
                                                  const conv::ProblemDescription& problem,
                                                  std::size_t* minWorkspaceSize,
                                                  std::size_t* maxWorkspaceSize) const
{
    MIOPEN_LOG_I2("");

    ctx.do_search             = false;
    ctx.disable_perfdb_access = true;

    auto minWs = std::numeric_limits<std::size_t>::max();
    auto maxWs = std::size_t{0};
    auto found = false;

    for(const auto& solver_id : solver::GetSolversByPrimitive(solver::Primitive::Convolution))
    {
        const auto algo = solver_id.GetAlgo();
        if(conv::IsAlgorithmDisabled(algo, ctx, problem))
            continue;
        const auto& s = solver_id.GetSolver();
        if(s.IsEmpty() || !s.IsApplicable(ctx, problem))
            continue;

        const auto ws = s.GetWorkspaceSize(ctx, problem);
        minWs         = std::min(minWs, ws);
        maxWs         = std::max(maxWs, ws);
        found         = true;
    }

    if(!found)
        MIOPEN_THROW(miopenStatusNotImplemented, "No applicable solver found");

    MIOPEN_LOG_I("min=" << minWs << " max=" << maxWs);
    *minWorkspaceSize = minWs;
    *maxWorkspaceSize = maxWs;
}

bool ConvolutionDescriptor::EnableTF32() const
{
    // TODO:(LYM) change back to && when TF32 is fully supported
    if((miopen::EnvEnableTF32() ||
        (static_cast<miopenMathType_t>(attribute.Get(MIOPEN_CONVOLUTION_ATTRIB_MATH_TYPE)) ==
         miopenMathDefault)))
        return true;
    return false;
}

std::ostream& operator<<(std::ostream& stream, const ConvolutionDescriptor& c)
{
    stream << "conv" << c.spatialDim << "d, ";
    MIOPEN_LOG_ENUM(stream, c.mode, miopenConvolution, miopenTranspose) << ", ";
    MIOPEN_LOG_ENUM(
        stream, c.paddingMode, miopenPaddingDefault, miopenPaddingSame, miopenPaddingValid)
        << ", ";

    LogRange(stream << "{", c.GetConvPads(), ", ") << "}, ";
    LogRange(stream << "{", c.GetConvStrides(), ", ") << "}, ";
    LogRange(stream << "{", c.GetConvDilations(), ", ") << "}, ";

    if(c.group_count > 1)
    {
        stream << c.group_count << ", ";
    }

    if(c.mode == miopenTranspose)
    {
        LogRange(stream << "{", c.GetTransposeConvPads(), ", ") << "}, ";
    }

    return stream;
}

void to_json(nlohmann::json& json, const ConvolutionAttribute::Gfx90aFp16alt& attribute)
{
    json = {{"value", attribute.value}};
}

void from_json(const nlohmann::json& json, ConvolutionAttribute::Gfx90aFp16alt& attribute)
{
    json.at("value").get_to(attribute.value);
}

void ConvolutionAttribute::Set(miopenConvolutionAttrib_t attr, int value)
{
    if(attr == MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL)
    {
        if(value < -1 || value > 1)
        {
            MIOPEN_THROW(miopenStatusBadParm,
                         "[Set conv attribute] Error: Attempt to set invalid value of "
                         "MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL: " +
                             std::to_string(value));
        }
        gfx90aFp16alt.value = value;
    }
    else if(attr == MIOPEN_CONVOLUTION_ATTRIB_DETERMINISTIC)
    {
        if(value < 0 || value > 1)
        {
            MIOPEN_THROW(miopenStatusBadParm,
                         "[Set conv attribute] Error: Attemp to set invalid value for "
                         "MIOPEN_CONVOLUTION_ATTRIB_DETERMINISTIC: " +
                             std::to_string(value));
        }
        deterministic.value = value;
    }
    else if(attr == MIOPEN_CONVOLUTION_ATTRIB_FP8_ROUNDING_MODE)
    {
        const auto rounding_mode = static_cast<miopenF8RoundingMode_t>(value);
        if(rounding_mode != miopenF8RoundingModeStochastic &&
           rounding_mode != miopenF8RoundingModeStandard)
        {
            MIOPEN_THROW(miopenStatusBadParm,
                         "[Set conv attribute] Error: Attempt to set invalid value for "
                         "MIOPEN_CONVOLUTION_ATTRIB_FP8_ROUNDING_MODE" +
                             std::to_string(value));
        }
        fp8rounding_mode.rounding_mode = rounding_mode;
    }
    else if(attr == MIOPEN_CONVOLUTION_ATTRIB_MATH_TYPE)
    {
        const auto math_type_ = static_cast<miopenMathType_t>(value);
        if(math_type_ != miopenMathDefault && math_type_ != miopenMathPedantic)
        {
            MIOPEN_THROW(miopenStatusBadParm,
                         "[Set conv attribute] Error: Attempt to set invalid value for "
                         "MIOPEN_CONVOLUTION_ATTRIB_MATH_TYPE: " +
                             std::to_string(value));
        }
        math_type.value = math_type_;
    }
    else
    {
        MIOPEN_THROW(miopenStatusBadParm,
                     "[Set conv attribute] Error: Attribute [" +
                         std::to_string(static_cast<int>(attr)) + "] does not exist.");
    }
}

int ConvolutionAttribute::Get(miopenConvolutionAttrib_t attr) const
{
    if(attr == MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL)
        return gfx90aFp16alt.value;
    else if(attr == MIOPEN_CONVOLUTION_ATTRIB_FP8_ROUNDING_MODE)
        return static_cast<int>(fp8rounding_mode.rounding_mode);
    else if(attr == MIOPEN_CONVOLUTION_ATTRIB_DETERMINISTIC)
        return deterministic.value;
    else if(attr == MIOPEN_CONVOLUTION_ATTRIB_MATH_TYPE)
        return math_type.value;
    MIOPEN_THROW(miopenStatusBadParm,
                 "[Get conv attribute] Error: Attribute [" +
                     std::to_string(static_cast<int>(attr)) + "] does not exist.");
}

void to_json(nlohmann::json& json, const ConvolutionAttribute& conv)
{
    json = {{"gfx90aFp16alt", conv.gfx90aFp16alt}};
}

void from_json(const nlohmann::json& json, ConvolutionAttribute& conv)
{
    json.at("gfx90aFp16alt").get_to(conv.gfx90aFp16alt);
}

void to_json(nlohmann::json& json, const ConvolutionDescriptor& conv)
{
    json = nlohmann::json{
        {"spatialDim", conv.spatialDim},
        {"mode", conv.mode},
        {"paddingMode", conv.paddingMode},
        {"pads", conv.pads},
        {"strides", conv.strides},
        {"dilations", conv.dilations},
        {"transOutputPads", conv.trans_output_pads},
        {"groupCount", conv.group_count},
        {"lowpQuant", conv.lowp_quant},
        {"attribute", conv.attribute},
    };
}

void from_json(const nlohmann::json& json, ConvolutionDescriptor& conv)
{
    json.at("spatialDim").get_to(conv.spatialDim);
    json.at("mode").get_to(conv.mode);
    json.at("paddingMode").get_to(conv.paddingMode);
    json.at("pads").get_to(conv.pads);
    json.at("strides").get_to(conv.strides);
    json.at("dilations").get_to(conv.dilations);
    json.at("transOutputPads").get_to(conv.trans_output_pads);
    json.at("groupCount").get_to(conv.group_count);
    json.at("lowpQuant").get_to(conv.lowp_quant);
    json.at("attribute").get_to(conv.attribute);
}

} // namespace miopen
