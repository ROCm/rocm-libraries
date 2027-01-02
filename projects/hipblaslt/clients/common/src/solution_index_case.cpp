// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "solution_index_case.hpp"

#include "hipblaslt_scaling_format.hpp"

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionProblemPredicates.hpp>
#include <Tensile/FusedA2A.hpp>
#include <Tensile/MXScaleFormat.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace
{
    std::optional<hipDataType> hipType(rocisa::DataType type)
    {
        switch(type)
        {
        case rocisa::DataType::Float:
            return HIP_R_32F;
        case rocisa::DataType::Double:
            return HIP_R_64F;
        case rocisa::DataType::Half:
            return HIP_R_16F;
        case rocisa::DataType::BFloat16:
            return HIP_R_16BF;
        case rocisa::DataType::Float8_fnuz:
            return HIP_R_8F_E4M3_FNUZ;
        case rocisa::DataType::BFloat8_fnuz:
            return HIP_R_8F_E5M2_FNUZ;
        case rocisa::DataType::Float8:
            return HIP_R_8F_E4M3;
        case rocisa::DataType::BFloat8:
            return HIP_R_8F_E5M2;
        case rocisa::DataType::Int8:
            return HIP_R_8I;
        case rocisa::DataType::Int32:
            return HIP_R_32I;
        case rocisa::DataType::ComplexFloat:
            return HIP_C_32F;
        case rocisa::DataType::ComplexDouble:
            return HIP_C_64F;
        case rocisa::DataType::Float4:
            return static_cast<hipDataType>(HIP_R_4F_E2M1);
        case rocisa::DataType::Float6:
            return static_cast<hipDataType>(HIP_R_6F_E2M3);
        case rocisa::DataType::BFloat6:
            return static_cast<hipDataType>(HIP_R_6F_E3M2);
        default:
            return std::nullopt;
        }
    }

    std::optional<hipblasComputeType_t> computeType(rocisa::DataType type)
    {
        switch(type)
        {
        case rocisa::DataType::Float:
        case rocisa::DataType::ComplexFloat:
            return HIPBLAS_COMPUTE_32F;
        case rocisa::DataType::Double:
        case rocisa::DataType::ComplexDouble:
            return HIPBLAS_COMPUTE_64F;
        case rocisa::DataType::Int32:
            return HIPBLAS_COMPUTE_32I;
        default:
            return std::nullopt;
        }
    }

    // A trailing C on the A/B index names marks a conjugated operand.
    std::string operationIdentifier(TensileLite::ContractionSolution::ProblemType const& p,
                                    bool                                                 conjugateA,
                                    bool                                                 conjugateB)
    {
        return std::string("Contraction_l_A") + (p.transA ? "lik" : "ilk") + (conjugateA ? "C" : "")
               + "_B" + (p.transB ? "jlk" : "ljk") + (conjugateB ? "C" : "") + "_Cijk_Dijk";
    }

    char operation(bool transposed, bool conjugated)
    {
        return conjugated ? 'C' : transposed ? 'T' : 'N';
    }

    // The activations a solution's predicate allows, when it restricts them.
    std::optional<std::vector<TensileLite::ActivationType>>
        allowedActivations(TensileLite::ContractionSolution const& solution)
    {
        using Problem   = TensileLite::ContractionProblemGemm;
        using WhiteList = TensileLite::Predicates::Contraction::ActivationEnumWhiteList;
        std::vector<std::shared_ptr<TensileLite::Predicates::Predicate<Problem>>> pending{
            solution.problemPredicate};
        while(!pending.empty())
        {
            auto predicate = pending.back();
            pending.pop_back();
            if(auto list = std::dynamic_pointer_cast<WhiteList>(predicate))
                return list->value;
            if(auto all
               = std::dynamic_pointer_cast<TensileLite::Predicates::And<Problem>>(predicate))
                pending.insert(pending.end(), all->value.begin(), all->value.end());
        }
        return std::nullopt;
    }

    std::optional<hipblaslt_bias_source> biasSource(int code)
    {
        // Serialized bias-source codes; 2 (C) does not occur in shipped solutions.
        switch(code)
        {
        case 0:
            return hipblaslt_bias_source::a;
        case 1:
            return hipblaslt_bias_source::b;
        case 3:
            return hipblaslt_bias_source::d;
        default:
            return std::nullopt;
        }
    }

    // The client's scaling mode for an MX operand, or nullopt when it has none.
    // `anyLayout`: the client accepts the preswizzled layout in every
    // orientation, which it does for FP4 x FP4.
    std::optional<hipblaslt_scaling_format> mxScaling(int              block,
                                                      rocisa::DataType scaleType,
                                                      int              format,
                                                      bool             transposed,
                                                      bool             isA,
                                                      bool             anyLayout)
    {
        using S = hipblaslt_scaling_format;
        using F = TensileLite::MXScaleFormat;
        if(format == static_cast<int>(F::HostPreSwizzle128x4))
            return block == 32 && scaleType == rocisa::DataType::E8
                       ? std::optional{S::Block_32_UE8M0_128_4_EXT}
                       : std::nullopt;
        if(format == static_cast<int>(F::HostPreSwizzle))
        {
            // Otherwise the gfx950 host-preswizzled layout needs A transposed
            // and B normal.
            if(block == 32 && scaleType == rocisa::DataType::E8 && (anyLayout || transposed == isA))
                return S::Block_32_UE8M0_32_8_EXT;
            return std::nullopt;
        }
        // The client prepares the gfx1250 tensor-data-movement layout itself.
        if(format != static_cast<int>(F::NoSwizzle)
           && format != static_cast<int>(F::InMemorySwizzle))
            return std::nullopt;
        bool const b32 = block == 32;
        if(block != 32 && block != 16)
            return std::nullopt;
        switch(scaleType)
        {
        case rocisa::DataType::E8:
            return b32 ? S::Block_32_UE8M0 : S::Block_16_UE8M0;
        case rocisa::DataType::Float8:
            return b32 ? S::Block_32_UE4M3 : S::Block_16_UE4M3;
        case rocisa::DataType::E5M3:
            return b32 ? S::Block_32_UE5M3 : S::Block_16_UE5M3;
        default:
            return std::nullopt;
        }
    }

    bool swizzleSupported(rocisa::DataType type)
    {
        // The client ignores swizzle flags for other storage types.
        return type == rocisa::DataType::Half || type == rocisa::DataType::BFloat16
               || type == rocisa::DataType::Float8_fnuz || type == rocisa::DataType::Float4
               || type == rocisa::DataType::Float6 || type == rocisa::DataType::BFloat6;
    }

    namespace P             = TensileLite::Predicates;
    namespace C             = P::Contraction;
    using Problem           = TensileLite::ContractionProblemGemm;
    using ProblemPredicate  = P::Predicate<Problem>;
    using ProblemPredicates = std::vector<std::shared_ptr<ProblemPredicate>>;

    bool isSizeCheck(std::string const& type)
    {
        static auto const types = std::array{C::SizeEqual::Type(),
                                             C::ProblemSizeEqual::Type(),
                                             C::SizeGreaterThan::Type(),
                                             C::SizeLessThan::Type(),
                                             C::SizeInRange::Type(),
                                             C::SizeMultiple::Type(),
                                             C::Free0SizeMultiple::Type(),
                                             C::Free1SizeMultiple::Type(),
                                             C::BatchSizeMultiple::Type(),
                                             C::BatchSizeEqual::Type(),
                                             C::BoundSizeMultiple::Type(),
                                             C::LeadingFree0SizesGreaterOrEqual::Type(),
                                             C::LeadingFree1SizesGreaterOrEqual::Type(),
                                             C::GlobalSplitUCheckMinK::Type(),
                                             C::SynchronizerSizeCheck::Type()};
        return std::find(types.begin(), types.end(), type) != types.end();
    }

    std::optional<std::string> collectSizeChecks(std::shared_ptr<ProblemPredicate> const& predicate,
                                                 ProblemPredicates&                       checks,
                                                 bool conjunctive = true)
    {
        if(!predicate)
            return std::nullopt;
        if(auto all = std::dynamic_pointer_cast<P::And<Problem>>(predicate))
        {
            for(auto const& child : all->value)
                if(auto reason = collectSizeChecks(child, checks, conjunctive))
                    return reason;
            return std::nullopt;
        }
        if(auto any = std::dynamic_pointer_cast<P::Or<Problem>>(predicate))
        {
            // AssertAnySizeLessThan emits an Or of upper bounds.
            if(conjunctive && !any->value.empty()
               && std::all_of(any->value.begin(), any->value.end(), [](auto const& child) {
                      return dynamic_cast<C::SizeLessThan const*>(child.get()) != nullptr;
                  }))
                checks.push_back(predicate);
            else
                for(auto const& child : any->value)
                    if(auto reason = collectSizeChecks(child, checks, false))
                        return reason;
            return std::nullopt;
        }
        if(auto none = std::dynamic_pointer_cast<P::Not<Problem>>(predicate))
            return collectSizeChecks(none->value, checks, false);

        auto const type = predicate->type();
        if(type == C::ScaleBlockSizeA::Type())
            return "W4A16 scale blocks for A are not supported";
        if(type == C::MaxProblemSizeGreaterThan::Type())
            return "unsupported size predicate: " + type;
        if(isSizeCheck(type))
        {
            if(!conjunctive)
                return "unsupported size predicate under Or or Not: " + type;
            checks.push_back(predicate);
        }
        return std::nullopt;
    }

    struct Sizes
    {
        int64_t m, n, k, batch = 1;
    };

    bool multiplySize(int64_t& size, size_t factor)
    {
        if(size <= 0 || factor == 0 || factor > std::numeric_limits<int64_t>::max() / size)
            return false;
        size *= factor;
        return true;
    }

    bool includeMultiple(int64_t& multiple, size_t factor)
    {
        return factor != 0 && multiplySize(multiple, factor / std::gcd(size_t(multiple), factor));
    }

    // Try the preferred shape and nearby predicate bounds, aligned to required
    // multiples. Return the first shape accepted by the native size predicates;
    // finding an optimal shape is not needed to exercise the selected solution.
    std::optional<Sizes> chooseSizes(TensileLite::ContractionSolution const& solution,
                                     ProblemPredicates const&                checks,
                                     Sizes                                   preferred,
                                     int64_t                                 kMultiple)
    {
        auto const& p = solution.problemType;
        // Problem size order: free0 (M), free1 (N), batch, bound (K).
        std::array<int64_t, 4>              want{preferred.m, preferred.n, 1, preferred.k};
        std::array<int64_t, 4>              multiple{1, 1, 1, kMultiple};
        std::array<std::vector<int64_t>, 4> hints;
        auto                                hint = [&](size_t index, size_t value) {
            if(index >= hints.size() || value > std::numeric_limits<int64_t>::max())
                return false;
            hints[index].push_back(value);
            return true;
        };
        auto factor = [&](size_t index, size_t value) {
            return index < multiple.size() && includeMultiple(multiple[index], value);
        };
        auto upperBound = [&](C::SizeLessThan const& check) {
            return check.index < hints.size()
                   && (check.value == 0
                       || hint(
                           check.index,
                           std::min<size_t>(check.value - 1, std::numeric_limits<int64_t>::max())));
        };
        for(auto const& check : checks)
        {
            bool valid = true;
            if(auto c = std::dynamic_pointer_cast<C::SizeEqual>(check))
                valid = hint(c->index, c->value);
            else if(auto c = std::dynamic_pointer_cast<C::ProblemSizeEqual>(check))
                valid = hint(c->index, c->value);
            else if(auto c = std::dynamic_pointer_cast<C::SizeGreaterThan>(check))
                valid = c->value < std::numeric_limits<int64_t>::max()
                        && hint(c->index, c->value + 1);
            else if(auto c = std::dynamic_pointer_cast<C::SizeLessThan>(check))
                valid = upperBound(*c);
            else if(auto any = std::dynamic_pointer_cast<P::Or<Problem>>(check))
            {
                // Each alternative can suggest a dimension. The original Or
                // checks the resulting shape alongside the other predicates.
                valid = std::all_of(any->value.begin(), any->value.end(), [&](auto const& child) {
                    auto bound = dynamic_cast<C::SizeLessThan const*>(child.get());
                    return bound && upperBound(*bound);
                });
            }
            else if(auto c = std::dynamic_pointer_cast<C::SizeInRange>(check))
            {
                valid = c->value.min < c->value.max && hint(c->index, c->value.min);
                if(valid && c->value.max <= std::numeric_limits<int64_t>::max())
                    valid = hint(c->index, c->value.max - 1);
            }
            else if(auto c = std::dynamic_pointer_cast<C::SizeMultiple>(check))
                valid = factor(c->index, c->value);
            else if(auto c = std::dynamic_pointer_cast<C::Free0SizeMultiple>(check))
                valid = c->index == 0 && factor(0, c->value);
            else if(auto c = std::dynamic_pointer_cast<C::Free1SizeMultiple>(check))
                valid = c->index == 0 && factor(1, c->value);
            else if(auto c = std::dynamic_pointer_cast<C::BatchSizeMultiple>(check))
                valid = c->index == 0 && factor(2, c->value);
            else if(auto c = std::dynamic_pointer_cast<C::BatchSizeEqual>(check))
                valid = c->index == 0 && hint(2, c->value);
            else if(auto c = std::dynamic_pointer_cast<C::BoundSizeMultiple>(check))
                valid = (c->index == 0 || c->index == -1) && factor(3, c->value);
            else if(auto c = std::dynamic_pointer_cast<C::LeadingFree0SizesGreaterOrEqual>(check))
                valid = hint(0, c->value);
            else if(auto c = std::dynamic_pointer_cast<C::LeadingFree1SizesGreaterOrEqual>(check))
                valid = hint(1, c->value);
            // With the problem's split unset, the minimum K is the solution's
            // split times a per-split minimum; one split or an automatic split
            // (-1) imposes none.
            else if(auto c = std::dynamic_pointer_cast<C::GlobalSplitUCheckMinK>(check))
            {
                valid = c->value[0] >= 0 && c->value[1] >= -1;
                if(c->value[1] > 1)
                    hints[3].push_back(int64_t(c->value[0]) * c->value[1]);
            }
            if(!valid)
                return std::nullopt;
        }
        std::array<std::vector<int64_t>, 4> candidates;
        for(int d = 0; d < 4; ++d)
        {
            std::vector<int64_t> values{want[d]};
            values.insert(values.end(), hints[d].begin(), hints[d].end());
            for(int64_t value : values)
            {
                int64_t const below = value / multiple[d] * multiple[d];
                int64_t const above = below <= std::numeric_limits<int64_t>::max() - multiple[d]
                                          ? below + multiple[d]
                                          : 0;
                for(int64_t v : {below, above})
                    if(v > 0
                       && std::find(candidates[d].begin(), candidates[d].end(), v)
                              == candidates[d].end())
                        candidates[d].push_back(v);
            }
            // Closest to the preferred size first; the larger one on a tie.
            std::stable_sort(candidates[d].begin(), candidates[d].end(), [&](int64_t a, int64_t b) {
                auto da = std::abs(a - want[d]), db = std::abs(b - want[d]);
                return da != db ? da < db : a > b;
            });
        }
        for(int64_t m : candidates[0])
            for(int64_t n : candidates[1])
                for(int64_t k : candidates[3])
                    for(int64_t batch : candidates[2])
                    {
                        int64_t mk = m, nk = n, mn = m;
                        if(batch > std::numeric_limits<int32_t>::max() || !multiplySize(mk, k)
                           || !multiplySize(nk, k) || !multiplySize(mn, n))
                            continue;
                        // Tensor extents and packed batch strides must fit the client.
                        int64_t elements = std::max({mk, nk, mn});
                        if(!multiplySize(elements, batch))
                            continue;
                        auto problem
                            = TensileLite::ContractionProblemGemm::GEMM_Strides(p.transA,
                                                                                p.transB,
                                                                                p.aType,
                                                                                p.bType,
                                                                                p.cType,
                                                                                p.dType,
                                                                                m,
                                                                                n,
                                                                                k,
                                                                                batch,
                                                                                p.transA ? k : m,
                                                                                mk,
                                                                                p.transB ? n : k,
                                                                                nk,
                                                                                m,
                                                                                mn,
                                                                                m,
                                                                                mn,
                                                                                0);
                        problem.setGroupedGemm(p.groupedGemm);
                        problem.setGroupedGemmCount(p.groupedGemm ? 2 : 1);
                        if(std::all_of(checks.begin(), checks.end(), [&](auto const& check) {
                               return (*check)(problem);
                           }))
                            return Sizes{m, n, k, batch};
                    }
        return std::nullopt;
    }
}

std::variant<Arguments, hipblaslt_client::UnsupportedSolution>
    hipblaslt_client::solutionIndexCase(TensileLite::ContractionSolution const& solution,
                                        SolutionCaseOptions const&              options)
{
    using Result        = std::variant<Arguments, UnsupportedSolution>;
    auto unsupported    = [](std::string reason) { return Result{UnsupportedSolution{reason}}; };
    auto const& p       = solution.problemType;
    auto const& mapping = solution.sizeMapping;

    if(options.reductionBlocks <= 0 || !std::isfinite(options.alpha)
       || !std::isfinite(options.beta))
        return unsupported("invalid case options");
    if(!p.useBeta && options.beta != 0)
        return unsupported("nonzero beta for a solution without beta");
    if(solution.index < 0 || !mapping.macroTile.x || !mapping.macroTile.y)
        return unsupported("invalid solution index or macro tile");
    if(p.sparse || p.useGateResidual || p.fusedA2A != TensileLite::FusedA2A::Disabled)
        return unsupported("sparse, gate residual or fused all-to-all");
    if(p.useInitialStridesAB || p.useInitialStridesCD || !p.stridedBatched)
        return unsupported("unusual strides or batching");
    if(mapping.adaptiveGemmGSUA)
        return unsupported("adaptive split-K");
    if(p.activationType != TensileLite::ActivationType::None
       && p.activationType != TensileLite::ActivationType::All
       && p.activationType != TensileLite::ActivationType::Hipblaslt_all)
        return unsupported("fixed activation");
    if(p.cType != p.dType)
        return unsupported("different C and D types");
    if(mapping.globalSplitU < -1 || (mapping.globalSplitU == 0 && !mapping.isPersistent()))
        return unsupported("invalid globalSplitU");
    bool conjA = false, conjB = false, matched = false;
    for(bool a : {false, true})
        for(bool b : {false, true})
            if(p.operationIdentifier == operationIdentifier(p, a, b))
                conjA = a, conjB = b, matched = true;
    if(!matched)
        return unsupported("contraction " + p.operationIdentifier);
    if((conjA && !p.transA) || (conjB && !p.transB))
        return unsupported("conjugation without transpose");

    ProblemPredicates checks;
    if(auto reason = collectSizeChecks(solution.problemPredicate, checks))
        return unsupported(*reason);

    auto a   = hipType(p.aType);
    auto b   = hipType(p.bType);
    auto c   = hipType(p.cType);
    auto cmp = computeType(p.computeType);
    if(!(a && b && c && cmp))
        return unsupported("datatype the client cannot express");

    // K covers reductionBlocks complete DepthU blocks per split. Persistent
    // schedules distribute the blocks themselves; an automatic split (-1) is
    // given two splits' worth. K must divide among the splits and cover whole
    // MX scale blocks; being a whole number of DepthU blocks is only preferred.
    int64_t const fixedSplit
        = mapping.isPersistent() || mapping.globalSplitU == -1 ? 1 : mapping.globalSplitU;
    int64_t const kSplits   = mapping.isPersistent()       ? 1
                              : mapping.globalSplitU == -1 ? 2
                                                           : mapping.globalSplitU;
    int64_t       requiredK = fixedSplit;
    int64_t       alignedK  = fixedSplit;
    if(!multiplySize(alignedK, mapping.depthU))
        return unsupported("invalid or overflowing reduction size");
    for(int block : {p.mxBlockA, p.mxBlockB})
        if(block && !(includeMultiple(requiredK, block) && includeMultiple(alignedK, block)))
            return unsupported("invalid or overflowing MX block size");
    int64_t preferredK = options.reductionBlocks;
    if(!multiplySize(preferredK, mapping.depthU) || !multiplySize(preferredK, kSplits))
        return unsupported("invalid or overflowing reduction size");
    if(auto remainder = preferredK % alignedK)
    {
        if(preferredK > std::numeric_limits<int64_t>::max() - (alignedK - remainder))
            return unsupported("overflowing aligned reduction size");
        preferredK += alignedK - remainder;
    }
    int64_t kMultiple = alignedK;
    if(options.reductionTail == ReductionTail::Partial)
    {
        if(preferredK > std::numeric_limits<int64_t>::max() - mapping.depthU / 2)
            return unsupported("overflowing reduction tail");
        preferredK += mapping.depthU / 2;
        kMultiple = requiredK;
    }

    int64_t preferredM = mapping.macroTile.x;
    int64_t preferredN = mapping.macroTile.y;
    if(options.tiles == TileCoverage::PartialTiles)
    {
        preferredM += preferredM / 2;
        preferredN += preferredN / 2;
    }
    auto sizes = chooseSizes(solution, checks, {preferredM, preferredN, preferredK}, kMultiple);
    if(!sizes)
        return unsupported("no candidate found for the solution's size predicates");
    int64_t const m = sizes->m, n = sizes->n, k = sizes->k;

    Arguments arg{};
    arg.init();
    std::strcpy(arg.function, "matmul");
    std::snprintf(arg.name, sizeof(arg.name), "idx%d", solution.index);
    std::strcpy(arg.category, "solution_index");
    arg.a_type = *a;
    arg.b_type = *b;
    arg.c_type = *c;
    arg.d_type = *c;
    // Real float and integer computation use their own scalar types;
    // double and complex scalars match C.
    arg.scale_type = p.computeType == rocisa::DataType::Float   ? HIP_R_32F
                     : p.computeType == rocisa::DataType::Int32 ? HIP_R_32I
                                                                : *c;
    arg.compute_type
        = p.f32XdlMathOp == rocisa::DataType::XFloat32 ? HIPBLAS_COMPUTE_32F_FAST_TF32 : *cmp;
    arg.transA      = operation(p.transA, conjA);
    arg.transB      = operation(p.transB, conjB);
    arg.batch_count = sizes->batch;
    arg.alpha       = options.alpha;
    arg.beta        = options.beta;
    // Bounded inputs keep MX products within FP16 outputs at large DepthU.
    arg.initialization         = (p.mxBlockA || p.mxBlockB) ? hipblaslt_initialization::hpl
                                                            : hipblaslt_initialization::rand_int;
    arg.algo_method            = 2;
    arg.solution_index         = solution.index;
    arg.requested_solution_num = 1;
    arg.norm_check             = 1;
    arg.norm_check_assert      = true;
    // Exact comparison flags reference rounding in scaled mixed FP8 and MX outputs.
    arg.unit_check     = 0;
    arg.allclose_check = 1;
    // The requested solution must run even if it does not guarantee a
    // uniform summation order.
    arg.uniform_summation_order  = 0;
    // A FAST_ACCUM variant runs only under the settings that select it.
    if(solution.sizeMapping.wmmaHighPrecisionVariant > TensileLite::WmmaHiPrec::Default)
    {
        arg.fast_accum              = 0;
        arg.uniform_summation_order = solution.sizeMapping.wmmaHighPrecisionVariant
                                      != TensileLite::WmmaHiPrec::FlipNegate;
    }
    arg.user_allocated_workspace = 128 * 1024 * 1024;

    // Explicit compute inputs: the client accepts narrow and FP32 types only;
    // with both unset, Int8 storage keeps Float computation.
    if(p.computeType == rocisa::DataType::Float
       && !(p.computeInputTypeA == p.aType && p.computeInputTypeB == p.bType
            && p.aType == rocisa::DataType::Int8 && p.bType == rocisa::DataType::Int8))
    {
        auto inputA = hipType(p.computeInputTypeA);
        auto inputB = hipType(p.computeInputTypeB);
        if(!inputA || !inputB || *inputA == HIP_R_8I || *inputB == HIP_R_8I)
            return unsupported("compute input type the client cannot express");
        arg.compute_input_typeA = *inputA;
        arg.compute_input_typeB = *inputB;
    }

    // Outputs the solution always writes: a gradient reduces into its bias or
    // differentiates its E input; E is used with ReLU (forward) or its
    // derivative (gradient).
    bool const gradient = p.useGradient, aux = p.useE;
    if(gradient && !aux && !p.useBias)
        return unsupported("gradient epilogue without bias or E");
    if(gradient || aux)
    {
        if(p.useBias)
        {
            std::optional<hipblaslt_bias_source> source;
            for(int code : p.biasSrcWhiteList)
                if((source = biasSource(code)))
                    break;
            auto const& types = p.biasDataTypeWhiteList;
            if(!source || types.empty())
                return unsupported("no usable bias source or type");
            bool const floatAllowed
                = std::find(types.begin(), types.end(), rocisa::DataType::Float) != types.end();
            auto biasType = hipType(floatAllowed ? rocisa::DataType::Float : types.front());
            if(!biasType)
                return unsupported("bias datatype the client cannot express");
            arg.bias_vector = true;
            arg.bias_type   = *biasType;
            arg.bias_source = *source;
        }
        arg.gradient = gradient;
        if(aux)
        {
            auto required
                = gradient ? TensileLite::ActivationType::DRelu : TensileLite::ActivationType::Relu;
            auto allowed = allowedActivations(solution);
            if(allowed && std::find(allowed->begin(), allowed->end(), required) == allowed->end())
                return unsupported("required ReLU activation not allowed");
            auto auxType = hipType(p.eType);
            if(!auxType)
                return unsupported("E datatype the client cannot express");
            arg.use_e           = true;
            arg.aux_type        = *auxType;
            arg.activation_type = hipblaslt_activation_type::relu;
        }
    }
    arg.amaxD = p.outputAmaxD;

    for(bool isA : {true, false})
    {
        int  block = isA ? p.mxBlockA : p.mxBlockB;
        bool swz   = isA ? p.swizzleTensorA : p.swizzleTensorB;
        if(swz && !swizzleSupported(isA ? p.aType : p.bType))
            return unsupported("swizzled storage type the client ignores");
        (isA ? arg.swizzle_a : arg.swizzle_b) = swz;
        if(!block)
            continue;
        if((isA ? p.mxBlockFreeA : p.mxBlockFreeB) != 1)
            return unsupported("MX scaling across the free dimension");
        auto mode
            = mxScaling(block,
                        isA ? p.mxTypeA : p.mxTypeB,
                        p.mxScaleFormat,
                        isA ? p.transA : p.transB,
                        isA,
                        p.aType == rocisa::DataType::Float4 && p.bType == rocisa::DataType::Float4);
        if(!mode)
            return unsupported("MX scale layout the client cannot express");
        (isA ? arg.scaleA : arg.scaleB) = *mode;
    }

    // A grouped solution runs two independent members of the chosen shape.
    int const members = p.groupedGemm ? 2 : 1;
    if(p.groupedGemm)
    {
        arg.grouped_gemm = members;
        arg.use_ext      = true;
        if(p.useBias && !arg.bias_vector)
        {
            auto const& sources = p.biasSrcWhiteList;
            if(p.useBias != 1 || std::find(sources.begin(), sources.end(), 3) == sources.end())
                return unsupported("grouped bias outside D rows");
            auto const&      types = p.biasDataTypeWhiteList;
            rocisa::DataType biasType
                = types.empty()
                          || std::find(types.begin(), types.end(), p.computeType) != types.end()
                      ? p.computeType
                      : types.front();
            auto hipBias = hipType(biasType);
            if(!hipBias)
                return unsupported("bias datatype the client cannot express");
            arg.bias_vector = true;
            arg.bias_type   = *hipBias;
            arg.bias_source = hipblaslt_bias_source::d;
        }
        // MX solutions also report scalar input scaling; their block scales
        // set above take its place.
        bool const mx = p.mxBlockA || p.mxBlockB;
        if(p.useScaleAB == "Scalar" && !mx)
            arg.scaleA = arg.scaleB = hipblaslt_scaling_format::Scalar;
        else if(!p.useScaleAB.empty() && !(mx && p.useScaleAB == "Scalar"))
            return unsupported("grouped input scaling " + p.useScaleAB);
        if(p.aType != p.bType)
        {
            // The descriptor-based grouped API rejects mixed A/B storage; the
            // dimension-based C++ API derives compute inputs from the compute enum.
            if(p.computeType == rocisa::DataType::Float
               && p.computeInputTypeA == rocisa::DataType::Half
               && p.computeInputTypeB == rocisa::DataType::Half)
                arg.compute_type = HIPBLAS_COMPUTE_32F_FAST_16F;
            else if(p.computeType == rocisa::DataType::Float
                    && p.computeInputTypeA == rocisa::DataType::BFloat16
                    && p.computeInputTypeB == rocisa::DataType::BFloat16)
                arg.compute_type = HIPBLAS_COMPUTE_32F_FAST_16BF;
            else
                return unsupported("mixed grouped compute inputs");
            arg.use_ext_setproblem = true;
        }
    }
    for(int i = 0; i < members; ++i)
    {
        arg.M[i] = m;
        arg.N[i] = n;
        arg.K[i] = k;
    }
    arg.raise_to_packed_layout(true);
    return arg;
}

bool hipblaslt_client::supportsGroupedDeviceUserArgs(
    TensileLite::ContractionSolution const& solution)
{
    auto const& p                    = solution.problemType;
    auto const& mapping              = solution.sizeMapping;
    bool const multiBufferConversion = mapping.globalAccumulation && mapping.globalAccumulation != 3
                                       && mapping.globalSplitU != 1;
    return p.groupedGemm && p.supportDeviceUserArguments && !p.mxBlockA && !p.mxBlockB
           && p.computeType == rocisa::DataType::Float
           && p.activationComputeDataType == rocisa::DataType::Float
           && (p.useScaleAlphaVec & 3) != 3 && p.useBias != 3 && !mapping.isPersistent()
           && !multiBufferConversion;
}
