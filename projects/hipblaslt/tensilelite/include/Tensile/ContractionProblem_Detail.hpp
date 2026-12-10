/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#pragma once

#include <Tensile/Comparison.hpp>

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/TensorDescriptor_Detail.hpp>

#include <tensilelitehost/export.h>

namespace TensileLite
{
    template <>
    struct Comparison<ContractionProblemGemm::FreeIndex>
    {
        enum
        {
            implemented = true
        };

        static int compare(ContractionProblemGemm::FreeIndex const& lhs,
                           ContractionProblemGemm::FreeIndex const& rhs)
        {
            return LexicographicCompare(lhs.d, rhs.d, lhs.c, rhs.c, lhs.i, rhs.i, lhs.isA, rhs.isA);
        }
    };

    template <>
    struct Comparison<ContractionProblemGemm::BatchIndex>
    {
        enum
        {
            implemented = true
        };

        static int compare(ContractionProblemGemm::BatchIndex const& lhs,
                           ContractionProblemGemm::BatchIndex const& rhs)
        {
            return LexicographicCompare(lhs.d, rhs.d, lhs.c, rhs.c, lhs.a, rhs.a, lhs.b, rhs.b);
        }
    };

    template <>
    struct Comparison<ContractionProblemGemm::BoundIndex>
    {
        enum
        {
            implemented = true
        };

        static int compare(ContractionProblemGemm::BoundIndex const& lhs,
                           ContractionProblemGemm::BoundIndex const& rhs)
        {
            return LexicographicCompare(lhs.a, rhs.a, lhs.b, rhs.b);
        }
    };

    template <>
    struct Comparison<ContractionProblemGemm>
    {
        enum
        {
            implemented = true
        };

        // CachingLibrary keys its solution caches on this comparison. It must cover every field
        // that a predicate in the shipped libraries reads and that hipBLASLt can set independently
        // of the rest of the key. The fields are split over two calls because one long
        // LexicographicCompare is not fully inlined and slows every hit.
        static int compare(ContractionProblemGemm const& lhs, ContractionProblemGemm const& rhs)
        {
            if(int rv = LexicographicCompare(lhs.operationIdentifier(),
                                             rhs.operationIdentifier(),
                                             lhs.highPrecisionAccumulate(),
                                             rhs.highPrecisionAccumulate(),
                                             lhs.kernelLanguage(),
                                             rhs.kernelLanguage(),
                                             lhs.deterministicMode(),
                                             rhs.deterministicMode(),
                                             lhs.a(),
                                             rhs.a(),
                                             lhs.b(),
                                             rhs.b(),
                                             lhs.c(),
                                             rhs.c(),
                                             lhs.d(),
                                             rhs.d(),
                                             lhs.e(),
                                             rhs.e(),
                                             lhs.computeInputTypeA(),
                                             rhs.computeInputTypeA(),
                                             lhs.computeInputTypeB(),
                                             rhs.computeInputTypeB(),
                                             lhs.workspaceSize(),
                                             rhs.workspaceSize(),
                                             lhs.stridedBatched(),
                                             rhs.stridedBatched(),
                                             lhs.groupedGemm(),
                                             rhs.groupedGemm(),
                                             lhs.performanceMetric(),
                                             rhs.performanceMetric(),
                                             lhs.activationType(),
                                             rhs.activationType(),
                                             lhs.activationComputeType(),
                                             rhs.activationComputeType(),
                                             lhs.activationNoGuard(),
                                             rhs.activationNoGuard(),
                                             lhs.useGradient(),
                                             rhs.useGradient(),
                                             lhs.useBias(),
                                             rhs.useBias(),
                                             lhs.biasSrc(),
                                             rhs.biasSrc(),
                                             lhs.useE(),
                                             rhs.useE(),
                                             lhs.useGateResidual(),
                                             rhs.useGateResidual(),
                                             lhs.useScaleAB(),
                                             rhs.useScaleAB(),
                                             lhs.useScaleCD(),
                                             rhs.useScaleCD(),
                                             lhs.useScaleAlphaVec(),
                                             rhs.useScaleAlphaVec(),
                                             lhs.outputAmaxD(),
                                             rhs.outputAmaxD(),
                                             lhs.outputPeerD(),
                                             rhs.outputPeerD(),
                                             lhs.f32XdlMathOp(),
                                             rhs.f32XdlMathOp(),
                                             lhs.swizzleTensorA(),
                                             rhs.swizzleTensorA(),
                                             lhs.swizzleTensorB(),
                                             rhs.swizzleTensorB(),
                                             lhs.mxScaleFormat(),
                                             rhs.mxScaleFormat(),
                                             lhs.fusedA2A(),
                                             rhs.fusedA2A(),
                                             lhs.fusedA2AExtent(),
                                             rhs.fusedA2AExtent(),
                                             lhs.world(),
                                             rhs.world(),
                                             lhs.a2aStagingKeep(),
                                             rhs.a2aStagingKeep(),
                                             lhs.mxBlockA(),
                                             rhs.mxBlockA(),
                                             lhs.mxBlockB(),
                                             rhs.mxBlockB(),
                                             lhs.mxBlockFreeA(),
                                             rhs.mxBlockFreeA(),
                                             lhs.mxBlockFreeB(),
                                             rhs.mxBlockFreeB(),
                                             lhs.mxTypeA(),
                                             rhs.mxTypeA(),
                                             lhs.mxTypeB(),
                                             rhs.mxTypeB(),
                                             lhs.getParams().smCountTarget(),
                                             rhs.getParams().smCountTarget(),
                                             lhs.getParams().streamKTileSchedulingMode(),
                                             rhs.getParams().streamKTileSchedulingMode(),
                                             lhs.getParams().uniformSummationOrder(),
                                             rhs.getParams().uniformSummationOrder()))
                return rv;
            return LexicographicCompare(lhs.bias().dataType(),
                                        rhs.bias().dataType(),
                                        lhs.getParams().activationEnum(),
                                        rhs.getParams().activationEnum(),
                                        // hipBLASLt sets this to the compute type, so it also
                                        // keys computeTypeElementSize() for WorkspaceCheck.
                                        lhs.amaxd().dataType(),
                                        rhs.amaxd().dataType(),
                                        // BufferLoadOffsetLimitCheck_Beta reads only beta == 0.
                                        lhs.beta() == 0.0,
                                        rhs.beta() == 0.0,
                                        // AlphaValue reads it.
                                        lhs.alphaRestriction(),
                                        rhs.alphaRestriction(),
                                        lhs.getParams().gsu(),
                                        rhs.getParams().gsu(),
                                        lhs.getParams().fallbackStatus(),
                                        rhs.getParams().fallbackStatus(),
                                        // A is Int4 in every w4a16 mode; compare the mode fields.
                                        lhs.scaleBlockSizeA(),
                                        rhs.scaleBlockSizeA(),
                                        lhs.scaleZeroPointA(),
                                        rhs.scaleZeroPointA(),
                                        lhs.int4EncodingA(),
                                        rhs.int4EncodingA(),
                                        lhs.getParams().deviceScalarAlpha(),
                                        rhs.getParams().deviceScalarAlpha());
        }
    };

    template <>
    struct CacheKey<ContractionProblemGemm>
    {
        enum
        {
            implemented = true
        };

        // Must append every field Comparison<ContractionProblemGemm> compares, in its order
        // (CachingLibrary_test reads both from this header and checks it).
        static void append(std::string& key, ContractionProblemGemm const& problem)
        {
            AppendCacheKeys(key,
                            problem.operationIdentifier(),
                            problem.highPrecisionAccumulate(),
                            problem.kernelLanguage(),
                            problem.deterministicMode(),
                            problem.a(),
                            problem.b(),
                            problem.c(),
                            problem.d(),
                            problem.e(),
                            problem.computeInputTypeA(),
                            problem.computeInputTypeB(),
                            problem.workspaceSize(),
                            problem.stridedBatched(),
                            problem.groupedGemm(),
                            problem.performanceMetric(),
                            problem.activationType(),
                            problem.activationComputeType(),
                            problem.activationNoGuard(),
                            problem.useGradient(),
                            problem.useBias(),
                            problem.biasSrc(),
                            problem.useE(),
                            problem.useGateResidual(),
                            problem.useScaleAB(),
                            problem.useScaleCD(),
                            problem.useScaleAlphaVec(),
                            problem.outputAmaxD(),
                            problem.outputPeerD(),
                            problem.f32XdlMathOp(),
                            problem.swizzleTensorA(),
                            problem.swizzleTensorB(),
                            problem.mxScaleFormat(),
                            problem.fusedA2A(),
                            problem.fusedA2AExtent(),
                            problem.world(),
                            problem.a2aStagingKeep(),
                            problem.mxBlockA(),
                            problem.mxBlockB(),
                            problem.mxBlockFreeA(),
                            problem.mxBlockFreeB(),
                            problem.mxTypeA(),
                            problem.mxTypeB(),
                            problem.getParams().smCountTarget(),
                            problem.getParams().streamKTileSchedulingMode(),
                            problem.getParams().uniformSummationOrder(),
                            problem.bias().dataType(),
                            problem.getParams().activationEnum(),
                            problem.amaxd().dataType(),
                            problem.beta() == 0.0,
                            problem.alphaRestriction(),
                            problem.getParams().gsu(),
                            problem.getParams().fallbackStatus(),
                            problem.scaleBlockSizeA(),
                            problem.scaleZeroPointA(),
                            problem.int4EncodingA(),
                            problem.getParams().deviceScalarAlpha());
        }
    };
} // namespace TensileLite

namespace std
{
    template <>
    struct hash<TensileLite::ContractionProblemGemm>
    {
        inline size_t operator()(TensileLite::ContractionProblemGemm const& problem) const
        {
            // Cached lookups include this flag because selection depends on it.
            return TensileLite::combine_hashes(
                TensileLite::hash_combine(problem.operationIdentifier(),
                                          problem.a(),
                                          problem.b(),
                                          problem.c(),
                                          problem.d(),
                                          problem.e(),
                                          problem.computeInputTypeA(),
                                          problem.computeInputTypeB(),
                                          problem.highPrecisionAccumulate(),
                                          problem.kernelLanguage(),
                                          problem.deterministicMode(),
                                          problem.workspaceSize(),
                                          problem.stridedBatched(),
                                          problem.groupedGemm(),
                                          problem.performanceMetric(),
                                          problem.activationType(),
                                          problem.activationComputeType(),
                                          problem.activationNoGuard(),
                                          problem.useGradient(),
                                          problem.useBias(),
                                          problem.biasSrc(),
                                          problem.useE(),
                                          problem.useGateResidual(),
                                          problem.useScaleAB(),
                                          problem.useScaleCD(),
                                          problem.useScaleAlphaVec(),
                                          problem.outputAmaxD(),
                                          problem.outputPeerD(),
                                          problem.f32XdlMathOp(),
                                          problem.swizzleTensorA(),
                                          problem.swizzleTensorB(),
                                          problem.mxScaleFormat(),
                                          problem.fusedA2A(),
                                          problem.fusedA2AExtent(),
                                          problem.world(),
                                          problem.a2aStagingKeep(),
                                          problem.mxBlockA(),
                                          problem.mxBlockB(),
                                          problem.mxBlockFreeA(),
                                          problem.mxBlockFreeB(),
                                          problem.mxTypeA(),
                                          problem.mxTypeB(),
                                          problem.getParams().smCountTarget(),
                                          problem.getParams().streamKTileSchedulingMode(),
                                          problem.getParams().uniformSummationOrder()),
                TensileLite::hash_combine(problem.bias().dataType(),
                                          problem.getParams().activationEnum(),
                                          problem.amaxd().dataType(),
                                          problem.beta() == 0.0,
                                          problem.alphaRestriction(),
                                          problem.getParams().gsu(),
                                          problem.getParams().fallbackStatus(),
                                          problem.scaleBlockSizeA(),
                                          problem.scaleZeroPointA(),
                                          problem.int4EncodingA(),
                                          problem.getParams().deviceScalarAlpha()));
        }
    };

    template <>
    struct hash<std::vector<TensileLite::ContractionProblemGemm>>
    {
        inline size_t
            operator()(std::vector<TensileLite::ContractionProblemGemm> const& problems) const
        {
            size_t hash = 0;
            for(auto const& problem : problems)
                hash += std::hash<TensileLite::ContractionProblemGemm>()(problem);
            return hash;
        }
    };

} // namespace std

