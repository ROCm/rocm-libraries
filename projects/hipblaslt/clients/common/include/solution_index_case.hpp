// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "hipblaslt_arguments.hpp"

#include <Tensile/ContractionSolution.hpp>

#include <cstdint>
#include <string>
#include <variant>

namespace hipblaslt_client
{
    // How the output covers macro tiles. SingleTile fills exactly one tile.
    // PartialTiles makes M and N one and a half tiles each, so four workgroups
    // run: one stores a whole tile and three store partial tiles at the M edge,
    // the N edge or both. Kernels store whole and partial tiles through
    // separate code.
    enum class TileCoverage
    {
        SingleTile,
        PartialTiles,
    };

    // Whether K is a whole number of DepthU blocks per split (None) or about
    // half a DepthU block longer (Partial), which runs the kernel's K tail.
    enum class ReductionTail
    {
        None,
        Partial,
    };

    // Choices the solution does not determine. reductionBlocks must be positive;
    // alpha and beta must be finite, and beta must be zero for a solution
    // without beta. Size predicates take precedence over tiles and
    // reductionTail: a solution that fixes or aligns a dimension keeps it.
    struct SolutionCaseOptions
    {
        // Complete DepthU blocks of K that each split reduces.
        int64_t       reductionBlocks = 8;
        double        alpha           = 1;
        double        beta            = 0;
        TileCoverage  tiles           = TileCoverage::SingleTile;
        ReductionTail reductionTail   = ReductionTail::None;
    };

    // Why the client could not express a case or the bounded size search
    // could not find a candidate.
    struct UnsupportedSolution
    {
        std::string reason;
    };

    // Build client Arguments for an already-selected solution. Translate its
    // types, layouts and required outputs, then choose dimensions accepted by
    // the supported size predicates.
    //
    // Prefer the output shape options.tiles describes and
    // options.reductionBlocks complete DepthU blocks of K per split (two splits
    // for automatic split-K, none for persistent schedules), plus the tail
    // options.reductionTail asks for. K is always a multiple of the split count
    // and of any MX scale block. Predicate bounds, multiples and disjunctions
    // of upper bounds supply alternative dimensions. SynchronizerSizeCheck only
    // validates candidates. Grouped solutions get two equal members. The
    // Arguments use packed data and enable norm and allclose output checks.
    //
    // The caller must run the normal client checks against the library build
    // that supplied the solution and the target device. A solution index is
    // local to that library build. Callers that need to confirm the dispatch
    // identity can verify it against solution.kernelName.
    std::variant<Arguments, UnsupportedSolution>
        solutionIndexCase(TensileLite::ContractionSolution const& solution,
                          SolutionCaseOptions const&              options = {});

    // Whether hipblaslt_ext::GroupedGemm::run(deviceUserArgs, stream) matches
    // the kernel's external-argument layout for a case built from solution.
    // DeviceUserArguments<float> is the fixed 196-byte non-MX record, so MX
    // grouped kernels (which read a 228-byte record with scale pointers and
    // strides), persistent schedules, and non-float activation compute types do
    // not match it.
    bool supportsGroupedDeviceUserArgs(TensileLite::ContractionSolution const& solution);
}
