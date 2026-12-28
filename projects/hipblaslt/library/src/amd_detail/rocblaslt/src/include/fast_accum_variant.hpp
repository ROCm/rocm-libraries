// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <Tensile/AMDGPU.hpp>
#include <Tensile/ContractionProblem.hpp>

// Whether the device library normally holds one kernel set per FAST_ACCUM setting for these
// types. Must agree with hasVariants in tensilelite/WmmaHighPrecisionVariants.py; the tests of both
// read tensilelite/Tests/unit/test_data/fast_accum_variant_types.inc. True for gfx1250-strict too:
// its library never has the precise kernels, and FAST_ACCUM 0 is reported as having no effect.
inline bool
    rocblaslt_has_fast_accum_variants(bool isGfx1250, rocisa::DataType a, rocisa::DataType b, bool sparse)
{
    const auto is8bitFloat = [](rocisa::DataType type) {
        return type == rocisa::DataType::Float8 || type == rocisa::DataType::BFloat8;
    };
    return isGfx1250 && is8bitFloat(a) && is8bitFloat(b) && !sparse;
}

inline bool rocblaslt_has_fast_accum_variants(const TensileLite::Hardware&               hardware,
                                              const TensileLite::ContractionProblemGemm& problem)
{
    const auto* gpu = dynamic_cast<const TensileLite::AMDGPU*>(&hardware);
    return rocblaslt_has_fast_accum_variants(
        gpu && gpu->processor == TensileLite::AMDGPU::Processor::gfx1250,
        problem.a().dataType(),
        problem.b().dataType(),
        problem.sparse());
}

enum class rocblaslt_fast_accum_match
{
    Serves, // the solution runs the accumulation the problem asks for
    NoEffect, // FAST_ACCUM 0, but the library has no precise kernels
    OtherVariant, // the solution belongs to another setting
};

// built is the solution's wmmaHighPrecisionVariant: -1 when its library has no variants.
inline rocblaslt_fast_accum_match
    rocblaslt_match_fast_accum(const TensileLite::Hardware&               hardware,
                               const TensileLite::ContractionProblemGemm& problem,
                               int                                        built)
{
    const int requested = problem.getParams().wmmaHighPrecisionVariant();
    if(built == requested)
        return rocblaslt_fast_accum_match::Serves;
    if(built >= 0)
        return rocblaslt_fast_accum_match::OtherVariant;
    return requested != 0 && rocblaslt_has_fast_accum_variants(hardware, problem)
               ? rocblaslt_fast_accum_match::NoEffect
               : rocblaslt_fast_accum_match::Serves;
}
