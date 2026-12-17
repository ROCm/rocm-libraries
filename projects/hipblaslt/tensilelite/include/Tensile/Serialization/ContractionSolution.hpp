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
 * Copies of the Software, and to permit persons to whom the Software is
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

#include <functional>

#include <Tensile/ContractionSolution.hpp>
#include <Tensile/Serialization/Base.hpp>

#include <tensilelitehost/export.h>

namespace TensileLite
{
    namespace Serialization
    {
        // The serialized internalArgsSupport map. It also carries the persistent
        // loop argument layout, which a solution takes only through Create().
        struct InternalArgsSupportRecord
        {
            ContractionSolution::InternalArgsSupport support;
            int                                      persistentLoopArgsVersion = 0;
        };

        template <typename IO>
        struct MappingTraits<ContractionSolution, IO>
        {
            using iot = IOTraits<IO>;
            static void mapping(IO& io, ContractionSolution& s)
            {
                if(!iot::outputting(io))
                {
                    iot::setError(io, "Read ContractionSolution through its shared_ptr mapping.");
                    return;
                }
                mapFields(io, s, true);
            }

            static void mapFields(IO& io, ContractionSolution& s, bool writing)
            {
                iot::mapRequired(io, "name", s.solutionName);
                iot::mapRequired(io, "kernelName", s.kernelName);
                iot::mapRequired(io, "index", s.index);
                iot::mapOptional(io, "solutionUid", s.solutionUid);

                iot::mapRequired(io, "hardwarePredicate", s.hardwarePredicate);
                iot::mapRequired(io, "problemPredicate", s.problemPredicate);
                iot::mapRequired(io, "taskPredicate", s.taskPredicate);

                iot::mapRequired(io, "debugKernel", s.debugKernel);
                iot::mapOptional(io, "libraryLogicIndex", s.libraryLogicIndex);
                iot::mapOptional(io, "ideals", s.ideals);
                iot::mapOptional(io, "linearModel", s.linearModel);

                iot::mapRequired(io, "sizeMapping", s.sizeMapping);
                if(writing)
                {
                    // Reads take these two first, for Create(). The mapping traits take a
                    // mutable value, so the descriptor is copied rather than cast.
                    CustomKernel descriptor = s.getCustomKernel();
                    iot::mapOptional(io, "customKernel", descriptor);
                    InternalArgsSupportRecord internalArgsSupport{
                        s.internalArgsSupport, s.persistentLoopArgsVersion()};
                    iot::mapRequired(io, "internalArgsSupport", internalArgsSupport);
                }
                iot::mapRequired(io, "problemType", s.problemType);
            }

            const static bool flow = false;
        };

        template <typename IO>
        struct MappingTraits<std::shared_ptr<ContractionSolution>, IO>
        {
            using iot = IOTraits<IO>;
            static void mapping(IO& io, std::shared_ptr<ContractionSolution>& p)
            {
                if(iot::outputting(io))
                {
                    PointerMappingTraits<ContractionSolution, IO>::mapping(io, p);
                    return;
                }

                CustomKernel descriptor;
                iot::mapOptional(io, "customKernel", descriptor);
                // Create() checks the descriptor's scheduling arguments against this version.
                InternalArgsSupportRecord internalArgsSupport;
                iot::mapRequired(io, "internalArgsSupport", internalArgsSupport);
                auto solution = ContractionSolution::Create(
                    std::move(descriptor), internalArgsSupport.persistentLoopArgsVersion);
                solution->internalArgsSupport = internalArgsSupport.support;
                MappingTraits<ContractionSolution, IO>::mapFields(io, *solution, false);
                // mapFields has read the problem type, which the checks need.
                solution->validateKernelArgumentDescriptor();
                p = std::move(solution);
            }

            const static bool flow = false;
        };

        template <typename IO>
        struct MappingTraits<CustomKernel, IO>
        {
            using iot = IOTraits<IO>;
            static void mapping(IO& io, CustomKernel& s)
            {
                iot::mapOptional(io, "name", s.name);
                iot::mapOptional(io, "args", s.args);
                iot::mapOptional(io, "macrotile", s.macrotile);
                iot::mapOptional(io, "threads", s.threads);
                iot::mapOptional(io, "grid", s.grid);
                iot::mapOptional(io, "workspaceType", s.workspaceType);
                iot::mapOptional(io, "workspaceSizePerElemC", s.workspaceSizePerElemC);
                iot::mapOptional(io, "workspaceSizePerElemBias", s.workspaceSizePerElemBias);
                iot::mapOptional(io, "generated", s.generated);
                iot::mapOptional(io, "occupancy", s.occupancy);
                iot::mapOptional(io, "uniformSummationOrder", s.uniformSummationOrder);
                iot::mapOptional(io, "unroll", s.unroll);
            }

            const static bool flow = false;
        };

        template <typename IO>
        struct MappingTraits<CustomArgDefinition, IO>
        {
            using iot = IOTraits<IO>;
            static void mapping(IO& io, CustomArgDefinition& s)
            {
                iot::mapRequired(io, "type", s.type);
                iot::mapRequired(io, "semantic", s.semantic);
                iot::mapOptional(io, "padding", s.padding, size_t(0));
                iot::mapOptional(io, "index", s.index, size_t(0));
            }
            const static bool flow = true;
        };

        template <typename IO>
        struct MappingTraits<SizeMapping, IO>
        {
            using iot = IOTraits<IO>;
            static void mapping(IO& io, SizeMapping& s)
            {
                iot::mapRequired(io, "waveNum", s.waveNum);
                iot::mapOptional(io, "WavefrontSize", s.WavefrontSize);

                iot::mapRequired(io, "workGroup", s.workGroupSize);
                iot::mapRequired(io, "threadTile", s.threadTile);
                iot::mapRequired(io, "macroTile", s.macroTile);
                iot::mapRequired(io, "matrixInstruction", s.matrixInstruction);
                iot::mapRequired(io, "grvwA", s.grvwA);
                iot::mapRequired(io, "grvwB", s.grvwB);
                iot::mapRequired(io, "gwvwC", s.gwvwC);
                iot::mapRequired(io, "gwvwD", s.gwvwD);

                iot::mapRequired(io, "staggerU", s.staggerU);
                iot::mapRequired(io, "staggerUMapping", s.staggerUMapping);
                iot::mapRequired(io, "depthU", s.depthU);
                iot::mapRequired(io, "globalSplitUPGR", s.globalSplitUPGR);
                iot::mapRequired(io, "globalSplitU", s.globalSplitU);
                iot::mapRequired(io, "staggerStrideShift", s.staggerStrideShift);
                iot::mapRequired(io, "workGroupMapping", s.workGroupMapping);

                iot::mapOptional(io, "packBatchDims", s.packBatchDims);
                iot::mapOptional(io, "packSummationDims", s.packSummationDims, 0);
                iot::mapOptional(io, "magicDivAlg", s.magicDivAlg);
                iot::mapOptional(io, "streamKAtomic", s.streamKAtomic);
                bool hasStrategy = !iot::outputting(io) && iot::hasKey(io, "tileProcessingStrategy");
                bool hasAssignment = !iot::outputting(io) && iot::hasKey(io, "workAssignment");
                std::string strategy = iot::outputting(io) ? toString(s.tileProcessingStrategy) : "None";
                std::string assignment = iot::outputting(io) ? toString(s.workAssignment) : "StaticGrid";
                iot::mapOptional(io, "tileProcessingStrategy", strategy, std::string("None"));
                iot::mapOptional(io, "workAssignment", assignment, std::string("StaticGrid"));
                if(!iot::outputting(io))
                {
                    // Validate names before ignoring inactive assignments or
                    // replacing selectors with their legacy equivalents.
                    auto parsedStrategy = enumFromString<TileProcessingStrategy>(strategy);
                    auto parsedAssignment = parseWorkAssignment(assignment);
                    // Prebuilt compatibility boundary: preserve names and ABI metadata.
                    bool hasLegacy = iot::hasKey(io, "streamK") || iot::hasKey(io, "streamKForceDPOnly");
                    int legacyMode = 0, legacyDP = 0;
                    iot::mapOptional(io, "streamK", legacyMode);
                    iot::mapOptional(io, "streamKForceDPOnly", legacyDP);
                    if(legacyDP != 0 && legacyDP != 1)
                        throw std::runtime_error("StreamKForceDPOnly must be 0 or 1");
                    if(legacyDP && (legacyMode != 3 || s.streamKAtomic != 0))
                        throw std::runtime_error("StreamKForceDPOnly requires non-atomic StreamK=3");
                    if(hasLegacy)
                    {
                        if(legacyMode != 0 && legacyMode != 3 && legacyMode != 4 && legacyMode != 5)
                            throw std::runtime_error("Unsupported legacy StreamK mode");
                        if(legacyDP && legacyMode != 3)
                            throw std::runtime_error("StreamKForceDPOnly requires StreamK=3");
                        auto expectedStrategy = legacyDP ? TileProcessingStrategy::DataParallel
                            : legacyMode ? TileProcessingStrategy::StreamK : TileProcessingStrategy::None;
                        auto expectedAssignment = legacyMode == 4 ? StreamK::WorkAssignment::DynamicWorkQueue
                            : legacyMode == 5 ? StreamK::WorkAssignment::Hybrid : StreamK::WorkAssignment::StaticGrid;
                        if((hasStrategy && parsedStrategy != expectedStrategy)
                           || (hasAssignment && expectedStrategy != TileProcessingStrategy::None
                               && parsedAssignment != expectedAssignment))
                            throw std::runtime_error("Conflicting legacy and canonical execution policy");
                        parsedStrategy = expectedStrategy;
                        parsedAssignment = expectedAssignment;
                        // Old nonpersistent records may retain inactive StreamK
                        // options. Normalize them only at this legacy boundary.
                        if(legacyMode == 0)
                            s.streamKAtomic = 0;
                    }
                    s.tileProcessingStrategy = parsedStrategy;
                    s.workAssignment = parsedStrategy == TileProcessingStrategy::None
                        ? StreamK::WorkAssignment::StaticGrid : parsedAssignment;
                    s.validateExecutionPolicy();
                }
                iot::mapOptional(io, "prefetchAcrossPersistent", s.prefetchAcrossPersistent);
                iot::mapOptional(io, "persistentKernel", s.persistentKernel, 0);
                iot::mapOptional(io, "persistentKernelAlongBatch", s.persistentKernelAlongBatch, false);
                iot::mapRequired(io, "sourceKernel", s.sourceKernel);

                iot::mapRequired(io, "globalAccumulation", s.globalAccumulation);
                iot::mapOptional(io, "adaptiveGemmGSUA", s.adaptiveGemmGSUA);
                iot::mapRequired(io, "workspaceSizePerElemC", s.workspaceSizePerElemC);
                iot::mapRequired(io, "workspaceSizePerElemBias", s.workspaceSizePerElemBias);

                iot::mapOptional(io, "activationFused", s.activationFused);

                iot::mapRequired(io, "workGroupMappingXCC", s.workGroupMappingXCC);
                iot::mapRequired(io, "workGroupMappingXCCGroup", s.workGroupMappingXCCGroup);

                iot::mapRequired(io, "globalSplitUCoalesced", s.globalSplitUCoalesced);
                iot::mapRequired(io,
                                 "globalSplitUWorkGroupMappingRoundRobin",
                                 s.globalSplitUWorkGroupMappingRoundRobin);
                iot::mapRequired(io, "CUOccupancy", s.CUOccupancy);
                iot::mapRequired(io, "PrefetchGlobalRead", s.PrefetchGlobalRead);
                iot::mapRequired(io, "MathClocksUnrolledLoop", s.MathClocksUnrolledLoop);
                iot::mapRequired(io, "synchronizerSizePerWG", s.synchronizerSizePerWG);
                iot::mapRequired(io, "nonTemporalA", s.nonTemporalA);
                iot::mapRequired(io, "nonTemporalB", s.nonTemporalB);
                iot::mapOptional(io, "temporalHintA", s.temporalHintA);
                iot::mapOptional(io, "temporalHintB", s.temporalHintB);
                iot::mapOptional(io, "hasTemporalHint", s.hasTemporalHint);
                iot::mapOptional(io, "adaptiveGemm", s.adaptiveGemm);
                iot::mapOptional(io, "adaptiveGemmNTAB", s.adaptiveGemmNTAB);
                iot::mapRequired(io, "customMainLoopScheduling", s.customMainLoopScheduling);
                iot::mapOptional(io, "useSubtileImpl", s.useSubtileImpl);
                iot::mapOptional(io, "SourceSwap", s.SourceSwap, false);
                iot::mapRequired(io, "NonTemporalD", s.NonTemporalD);
                iot::mapRequired(io, "WaveSeparateGlobalReadA", s.WaveSeparateGlobalReadA);
                iot::mapRequired(io, "WaveSeparateGlobalReadB", s.WaveSeparateGlobalReadB);
                iot::mapRequired(io, "UnrollLoopSwapGlobalReadOrder", s.UnrollLoopSwapGlobalReadOrder);
                iot::mapRequired(io, "DirectToVgprA", s.DirectToVgprA);
                iot::mapRequired(io, "DirectToVgprB", s.DirectToVgprB);
                iot::mapRequired(io, "NumLoadsCoalescedA", s.NumLoadsCoalescedA);
                iot::mapRequired(io, "NumLoadsCoalescedB", s.NumLoadsCoalescedB);
                iot::mapRequired(io, "WaveGroup", s.waveGroup);
                iot::mapRequired(io, "VectorWidthA", s.VectorWidthA);
                iot::mapRequired(io, "VectorWidthB", s.VectorWidthB);
                iot::mapRequired(io, "LocalSplitU", s.LocalSplitU);
                iot::mapRequired(io, "DirectToLdsA", s.DirectToLdsA);
                iot::mapRequired(io, "DirectToLdsB", s.DirectToLdsB);
                iot::mapOptional(io, "OneLDSBuffer", s.OneLDSBuffer);
                iot::mapOptional(io, "UnrollMajorLDSA", s.UnrollMajorLDSA);
                iot::mapOptional(io, "UnrollMajorLDSB", s.UnrollMajorLDSB);
                iot::mapOptional(io, "enableLDSTrA", s.enableLDSTrA);
                iot::mapOptional(io, "enableLDSTrB", s.enableLDSTrB);
                iot::mapOptional(io, "ExpertSchedulingMode", s.expertSchedulingMode);
                iot::mapOptional(io, "clusterDim", s.clusterDim);
                iot::mapOptional(io, "BufferLoad", s.BufferLoad);
                iot::mapOptional(io, "BufferStore", s.BufferStore);
                iot::mapOptional(io, "temporalHintD", s.temporalHintD);
                iot::mapOptional(io, "PrefetchLocalRead", s.PrefetchLocalRead);
                iot::mapOptional(io, "HalfPLR", s.HalfPLR);
                iot::mapOptional(io, "PrefetchGL2", s.PrefetchGL2);
                iot::mapOptional(io, "TDMInst", s.TDMInst);
                iot::mapOptional(io, "TDMFuse", s.TDMFuse);
                iot::mapOptional(io, "Multicast", s.Multicast);
                iot::mapOptional(io, "a2aSubRounds", s.a2aSubRounds);
            }

            const static bool flow = false;
        };

        template <typename IO>
        struct MappingTraits<InternalArgsSupportRecord, IO>
        {
            using iot = IOTraits<IO>;
            static void mapping(IO& io, InternalArgsSupportRecord& record)
            {
                auto& s = record.support;
                iot::mapRequired(io, "version", s.version);
                iot::mapOptional(
                    io, "persistentLoopArgsVersion", record.persistentLoopArgsVersion, 0);
                iot::mapRequired(io, "gsu", s.gsu);
                iot::mapRequired(io, "wgm", s.wgm);
                iot::mapRequired(io, "staggerU", s.staggerU);
                // Optional so older logic files that omit the field deserialize
                // as false (no per-tile extra-iters capability).
                iot::mapOptional(io, "perTileExtraIters", s.perTileExtraIters);
                // Optional so older logic files deserialize as false.
                iot::mapOptional(io, "arrivalFixup", s.arrivalFixup);
                iot::mapOptional(io, "dynamicUnevenParts", s.dynamicUnevenParts);
                iot::mapOptional(io, "dynamicParallel", s.dynamicParallel);
                iot::mapOptional(io, "occupancyProbe", s.occupancyProbe);
                iot::mapOptional(io, "pureGemmArgBit", s.pureGemmArgBit);
                iot::mapOptional(io, "groupedNativeArgs", s.groupedNativeArgs);
                iot::mapRequired(io, "useUniversalArgs", s.useUniversalArgs);
                iot::mapRequired(io, "useSFC", s.useSFC);
            }

            const static bool flow = false;
        };

        template <typename IO>
        struct MappingTraits<ContractionSolution::ProblemType, IO>
        {
            using iot = IOTraits<IO>;
            static void mapping(IO& io, ContractionSolution::ProblemType& s)
            {
                iot::mapRequired(io, "operationIdentifier", s.operationIdentifier);

                iot::mapRequired(io, "transA", s.transA);
                iot::mapRequired(io, "transB", s.transB);
                iot::mapRequired(io, "aType", s.aType);
                iot::mapRequired(io, "bType", s.bType);
                iot::mapRequired(io, "cType", s.cType);
                iot::mapRequired(io, "dType", s.dType);
                iot::mapOptional(io, "eType", s.eType);
                iot::mapRequired(io, "computeInputTypeA", s.computeInputTypeA);
                iot::mapRequired(io, "computeInputTypeB", s.computeInputTypeB);
                iot::mapRequired(io, "computeType", s.computeType);
                iot::mapOptional(io, "useGradient", s.useGradient);
                iot::mapRequired(io, "useBeta", s.useBeta);
                iot::mapOptional(io, "useBias", s.useBias);
                iot::mapOptional(io, "useE", s.useE);
                iot::mapOptional(io, "useGateResidual", s.useGateResidual);
                iot::mapOptional(io, "useScaleAB", s.useScaleAB);
                iot::mapOptional(io, "useScaleCD", s.useScaleCD);
                iot::mapOptional(io, "useScaleAlphaVec", s.useScaleAlphaVec);
                iot::mapOptional(io, "outputAmaxD", s.outputAmaxD);
                iot::mapOptional(io, "outputPeerD", s.outputPeerD);
                iot::mapRequired(io, "highPrecisionAccumulate", s.highPrecisionAccumulate);
                iot::mapOptional(io, "useInitialStridesAB", s.useInitialStridesAB);
                iot::mapOptional(io, "useInitialStridesCD", s.useInitialStridesCD);
                iot::mapOptional(io, "stridedBatched", s.stridedBatched);
                iot::mapOptional(io, "groupedGemm", s.groupedGemm);
                iot::mapOptional(io, "activationType", s.activationType);
                iot::mapOptional(io, "activationArgLength", s.activationArgLength);
                iot::mapOptional(io, "activationComputeDataType", s.activationComputeDataType);
                iot::mapOptional(io, "activationNoGuard", s.activationNoGuard);
                iot::mapOptional(io, "biasSrcWhiteList", s.biasSrcWhiteList);
                iot::mapOptional(io, "biasDataTypeWhiteList", s.biasDataTypeWhiteList);
                iot::mapOptional(io, "gateResidualDataTypeWhiteList", s.gateResidualDataTypeWhiteList);
                iot::mapOptional(io, "sparse", s.sparse);
                iot::mapOptional(io, "f32XdlMathOp", s.f32XdlMathOp);
                iot::mapOptional(io, "supportDeviceUserArguments", s.supportDeviceUserArguments);
                iot::mapOptional(io, "mxBlockA", s.mxBlockA);
                iot::mapOptional(io, "mxBlockFreeA", s.mxBlockFreeA);
                iot::mapOptional(io, "mxTypeA", s.mxTypeA);
                iot::mapOptional(io, "mxBlockB", s.mxBlockB);
                iot::mapOptional(io, "mxBlockFreeB", s.mxBlockFreeB);
                iot::mapOptional(io, "mxTypeB", s.mxTypeB);
                iot::mapOptional(io, "swizzleTensorA", s.swizzleTensorA);
                iot::mapOptional(io, "swizzleTensorB", s.swizzleTensorB);
                iot::mapOptional(io, "fusedA2A", s.fusedA2A);
                iot::mapOptional(io, "stochasticRounding", s.stochasticRounding);
                iot::mapOptional(io, "metadataLayout", s.metadataLayout);
                // mxScaleFormat is mapped as optional so logic files that omit it
                // (e.g. non-MX problems) deserialize cleanly with the default 0 = NoSwizzle.
                iot::mapOptional(io, "mxScaleFormat", s.mxScaleFormat);
            }

            const static bool flow = false;
        };

        template <typename IO>
        struct MappingTraits<ContractionSolution::LinearModel, IO>
        {
            using iot = IOTraits<IO>;
            static void mapping(IO& io, ContractionSolution::LinearModel& s)
            {
                iot::mapOptional(io, "slope", s.slope, 1.0);
                // Not defaulted: -0.0 compares equal to the 0.0 an absent key
                // means, so omitting it would drop the sign.
                iot::mapOptional(io, "intercept", s.intercept);
                iot::mapOptional(io, "max", s.max, 1000.0);
            }

            const static bool flow = false;
        };

        template <typename IO>
        struct MappingTraits<BufferLoadCheckPacket, IO>
        {
            using iot = IOTraits<IO>;
            static void mapping(IO& io, BufferLoadCheckPacket& s)
            {
                iot::mapRequired(io, "ShiftPtrElemA", s.shiftPtrElemA);
                iot::mapRequired(io, "ShiftPtrElemB", s.shiftPtrElemB);
                iot::mapRequired(io, "DUorMT0", s.depthUorMT0);
                iot::mapRequired(io, "DUorMT1", s.depthUorMT1);
            }

            const static bool flow = false;
        };

        template <typename IO>
        struct MappingTraits<GL2PrefetchSAddrCheckPacket, IO>
        {
            using iot = IOTraits<IO>;
            static void mapping(IO& io, GL2PrefetchSAddrCheckPacket& s)
            {
                iot::mapRequired(io, "TLUA", s.tluA);
                iot::mapRequired(io, "TLUB", s.tluB);
                iot::mapRequired(io, "DepthUA", s.depthUA);
                iot::mapRequired(io, "DepthUB", s.depthUB);
                iot::mapRequired(io, "ClusterMT0", s.clusterMT0);
                iot::mapRequired(io, "ClusterMT1", s.clusterMT1);
                iot::mapRequired(io, "DepthU", s.depthU);
                iot::mapRequired(io, "MatrixInstK", s.matrixInstK);
                iot::mapRequired(io, "MXBlockA", s.mxBlockA);
                iot::mapRequired(io, "MXBlockB", s.mxBlockB);
                iot::mapRequired(io, "MXBlockFreeA", s.mxBlockFreeA);
                iot::mapRequired(io, "MXBlockFreeB", s.mxBlockFreeB);
                iot::mapRequired(io, "Metadata", s.metadata);
                iot::mapRequired(io, "TLUMetadata", s.tluMetadata);
                iot::mapRequired(io, "DepthUMetadata", s.depthUMetadata);
                iot::mapRequired(io, "ClusterMTMetadata", s.clusterMTMetadata);
            }

            const static bool flow = false;
        };
    } // namespace Serialization
} // namespace TensileLite
