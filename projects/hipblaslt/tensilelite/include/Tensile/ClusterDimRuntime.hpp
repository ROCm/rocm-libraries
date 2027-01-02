/* ************************************************************************
 * Copyright Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 * ************************************************************************ */

// Runtime ClusterDim: one compiled kernel launched with any cluster shape of a supported set.
//
// Authoring uses ClusterDim = [-1, -1], which derivation rewrites to the representative of mode 2
// (ModeAll) and sets SizeMapping::clusterDimRuntime. A solution with clusterDimRuntime != 0 reads
// its cluster shape from the launch (ttmp6) instead of from its compile-time ClusterDim. The shapes
// it supports are the set below; SizeMapping::clusterDim keeps the representative.
// Launch shape resolution (ContractionSolution::clusterDimFor): problem request, else
// TENSILE_CLUSTER_DIM, else origami::select_cluster_dim (gfx1250; sides 1/2/4, including 1x1 which
// falls back to the representative), else the representative. ModeAll covers every non-1x1
// candidate select_cluster_dim can return.
//
// The sets mirror CLUSTER_DIM_RUNTIME_SETS in tensilelite/Common/Utilities.py: keep them in sync.
// Every shape is [Cs, Ck] with both axes powers of two, Cs * Ck <= 16, and 1x1 is never in a set.

#pragma once

#include <Tensile/geom.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace TensileLite
{
    namespace ClusterDimRuntime
    {
        // ClusterDimRuntime modes (ValidParameters.py "ClusterDimRuntime").
        constexpr int ModeNone = 0;
        constexpr int ModeThin = 1; // 1x2 1x4 1x8 2x1 4x1 8x1
        constexpr int ModeAll  = 2; // thin shapes plus 2x2 2x4 4x2 4x4
        constexpr int ModePair = 3; // 1x2 2x1

        inline std::vector<dim3> shapes(int mode)
        {
            static const std::array<dim3, 6> thin{
                dim3{1, 2, 1}, dim3{1, 4, 1}, dim3{1, 8, 1}, dim3{2, 1, 1}, dim3{4, 1, 1}, dim3{8, 1, 1}};
            switch(mode)
            {
            case ModeNone:
                return {};
            case ModeThin:
                return {thin.begin(), thin.end()};
            case ModeAll:
            {
                std::vector<dim3> rv{thin.begin(), thin.end()};
                for(dim3 const& s : {dim3{2, 2, 1}, dim3{2, 4, 1}, dim3{4, 2, 1}, dim3{4, 4, 1}})
                    rv.push_back(s);
                return rv;
            }
            case ModePair:
                return {dim3{1, 2, 1}, dim3{2, 1, 1}};
            default:
                throw std::invalid_argument("Unknown ClusterDimRuntime mode "
                                            + std::to_string(mode));
            }
        }

        // The shape ClusterDim is set to for a kernel of this mode: largest Ck, then largest Cs.
        inline dim3 representative(int mode)
        {
            auto set = shapes(mode);
            if(set.empty())
                return dim3{1, 1, 1};
            return *std::max_element(set.begin(), set.end(), [](dim3 const& a, dim3 const& b) {
                return a.y != b.y ? a.y < b.y : a.x < b.x;
            });
        }

        inline bool supports(int mode, dim3 const& shape)
        {
            auto set = shapes(mode);
            return std::any_of(set.begin(), set.end(), [&](dim3 const& s) {
                return s.x == shape.x && s.y == shape.y && shape.z == 1;
            });
        }

        // Largest Cs and Ck over the set: what an offset bound that grows with the cluster must allow.
        inline dim3 maxExtents(int mode)
        {
            dim3 rv{1, 1, 1};
            for(dim3 const& s : shapes(mode))
            {
                rv.x = std::max(rv.x, s.x);
                rv.y = std::max(rv.y, s.y);
            }
            return rv;
        }

        // TENSILE_CLUSTER_DIM="CsxCk" forces the launch shape of every runtime-ClusterDim kernel
        // (experiments and validation). {0, 0, 0} when unset.
        inline dim3 environmentOverride()
        {
            static const dim3 value = [] {
                const char* text = std::getenv("TENSILE_CLUSTER_DIM");
                if(!text || !*text)
                    return dim3{0, 0, 0};
                unsigned cs = 0, ck = 0;
                char     sep = 0;
                std::istringstream in(text);
                if(!(in >> cs >> sep >> ck) || (sep != 'x' && sep != 'X') || cs == 0 || ck == 0)
                    throw std::invalid_argument(
                        std::string("TENSILE_CLUSTER_DIM must look like 2x1, got '") + text + "'");
                return dim3{cs, ck, 1};
            }();
            return value;
        }

        // The launch shape of a runtime-ClusterDim solution of ``mode``: the request when there is one
        // (``requested`` nonzero), else the environment override, else the representative.
        // ContractionSolution::clusterDimFor fills ``requested`` from origami::select_cluster_dim
        // when neither request nor TENSILE_CLUSTER_DIM is set (and hardware is available).
        // Throws when the shape is not in the solution's set.
        inline dim3 resolve(int mode, dim3 const& requested, std::string const& kernelName)
        {
            dim3 shape = requested;
            if(shape.x == 0 || shape.y == 0)
                shape = environmentOverride();
            if(shape.x == 0 || shape.y == 0)
                return representative(mode);
            if(!supports(mode, shape))
                throw std::invalid_argument("ClusterDim " + std::to_string(shape.x) + "x"
                                            + std::to_string(shape.y)
                                            + " is not supported by runtime-ClusterDim kernel '"
                                            + kernelName + "' (ClusterDimRuntime="
                                            + std::to_string(mode) + ")");
            return shape;
        }
    }
}
