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

#include <Tensile/Serialization/Base.hpp>
#include <Tensile/Serialization/Predicates.hpp>

#include <Tensile/ContractionProblemPredicates.hpp>
#include <Tensile/Predicates.hpp>

#include <algorithm>
#include <string>
#include <tuple>
#include <vector>

#include <tensilelitehost/export.h>

namespace TensileLite
{
    namespace Serialization
    {
        template <typename IO>
        struct SubclassMappingTraits<Predicates::Predicate<ContractionProblemGemm>, IO>
            : public DefaultSubclassMappingTraits<
                  SubclassMappingTraits<Predicates::Predicate<ContractionProblemGemm>, IO>,
                  Predicates::Predicate<ContractionProblemGemm>,
                  IO>
        {
            using Self = SubclassMappingTraits<Predicates::Predicate<ContractionProblemGemm>, IO>;
            using Base = DefaultSubclassMappingTraits<
                SubclassMappingTraits<Predicates::Predicate<ContractionProblemGemm>, IO>,
                Predicates::Predicate<ContractionProblemGemm>,
                IO>;
            using SubclassMap = typename Base::SubclassMap;
            const static SubclassMap subclasses;

            using Generic = PredicateMappingTraits<ContractionProblemGemm, IO>;

            static SubclassMap GetSubclasses()
            {
                SubclassMap rv(
                    {Base::template Pair<Predicates::Contraction::Free0SizeMultiple>(),
                     Base::template Pair<Predicates::Contraction::Free1SizeMultiple>(),
                     Base::template Pair<Predicates::Contraction::BatchSizeMultiple>(),
                     Base::template Pair<Predicates::Contraction::BatchSizeEqual>(),
                     Base::template Pair<Predicates::Contraction::SynchronizerSizeCheck>(),
                     Base::template Pair<Predicates::Contraction::BoundSizeMultiple>(),
                     Base::template Pair<Predicates::Contraction::MaxProblemSizeGreaterThan>(),
                     Base::template Pair<
                         Predicates::Contraction::LeadingFree0SizesGreaterOrEqual>(),
                     Base::template Pair<
                         Predicates::Contraction::LeadingFree1SizesGreaterOrEqual>(),
                     Base::template Pair<Predicates::Contraction::SizeEqual>(),
                     Base::template Pair<Predicates::Contraction::SizeGreaterThan>(),
                     Base::template Pair<Predicates::Contraction::SizeLessThan>(),
                     Base::template Pair<Predicates::Contraction::SizeMultiple>(),
                     Base::template Pair<Predicates::Contraction::StrideAEqual>(),
                     Base::template Pair<Predicates::Contraction::StrideBEqual>(),
                     Base::template Pair<Predicates::Contraction::StrideAMultiple>(),
                     Base::template Pair<Predicates::Contraction::StrideBMultiple>(),
                     Base::template Pair<Predicates::Contraction::TensorBytesLessThan>(),
                     Base::template Pair<Predicates::Contraction::MXScalesPreSwizzled>(),
                     Base::template Pair<Predicates::Contraction::WmmaHighPrecisionVariantEqual>(),
                     Base::template Pair<Predicates::Contraction::StrideCEqual>(),
                     Base::template Pair<Predicates::Contraction::StrideDEqual>(),
                     Base::template Pair<Predicates::Contraction::LDCEqualsLDD>(),
                     Base::template Pair<Predicates::Contraction::CEqualsD>(),
                     Base::template Pair<Predicates::Contraction::AIGreaterThanEqual>(),
                     Base::template Pair<Predicates::Contraction::AILessThanEqual>(),
                     Base::template Pair<Predicates::Contraction::AmaxDCheck>(),
                     Base::template Pair<Predicates::Contraction::PeerDCheck>(),
                     Base::template Pair<Predicates::Contraction::AlphaValue>(),
                     Base::template Pair<Predicates::Contraction::BetaValue>(),
                     Base::template Pair<Predicates::Contraction::BetaZero>(),
                     Base::template Pair<Predicates::Contraction::BetaOne>(),
                     Base::template Pair<Predicates::Contraction::HighPrecisionAccumulateEqual>(),
                     Base::template Pair<Predicates::Contraction::KernelLanguageCompatible>(),
                     Base::template Pair<Predicates::Contraction::DeterministicModeEqual>(),
                     Base::template Pair<Predicates::Contraction::TypesEqual>(),
                     Base::template Pair<Predicates::Contraction::OperationIdentifierEqual>(),
                     Base::template Pair<Predicates::Contraction::BufferLoadOffsetLimitCheck>(),
                     Base::template Pair<
                         Predicates::Contraction::BufferLoadOffsetLimitCheck_Beta>(),
                     Base::template Pair<Predicates::Contraction::BufferStoreOffsetLimitCheck>(),
                     Base::template Pair<
                         Predicates::Contraction::GL2PrefetchSAddrOffsetLimitCheck>(),
                     Base::template Pair<Predicates::Contraction::BufferAddressingLimitCheck>(),
                     Base::template Pair<Predicates::Contraction::WorkgroupNumberCheck>(),
                     Base::template Pair<Predicates::Contraction::PersistentKernelCheck>(),
                     Base::template Pair<Predicates::Contraction::GlobalSplitUCheckMinK>(),
                     Base::template Pair<Predicates::Contraction::CDStridesEqual>(),
                     Base::template Pair<Predicates::Contraction::StridedBatchedEqual>(),
                     Base::template Pair<Predicates::Contraction::GroupedGemmEqual>(),
                     Base::template Pair<Predicates::Contraction::CUEfficiency>(),
                     Base::template Pair<Predicates::Contraction::ExperimentalMLP>(),
                     Base::template Pair<Predicates::Contraction::ExperimentalStreamK>(),
                     Base::template Pair<Predicates::Contraction::EqualityMatching>(),
                     Base::template Pair<Predicates::Contraction::RangeMatching>(),
                     Base::template Pair<Predicates::Contraction::FreeSizeMatching>(),
                     Base::template Pair<Predicates::Contraction::PredictionMatching>(),
                     Base::template Pair<Predicates::Contraction::GridBasedMatching>(),
                     Base::template Pair<Predicates::Contraction::MeshBasedMatching>(),
                     Base::template Pair<Predicates::Contraction::UseGradientEqual>(),
                     Base::template Pair<Predicates::Contraction::ActivationCheck>(),
                     Base::template Pair<Predicates::Contraction::ActivationComputeTypeEqual>(),
                     Base::template Pair<Predicates::Contraction::ActivationNoGuardEqual>(),
                     Base::template Pair<Predicates::Contraction::ActivationEnumWhiteList>(),
                     Base::template Pair<Predicates::Contraction::UseBiasCheck>(),
                     Base::template Pair<Predicates::Contraction::UseEEqual>(),
                     Base::template Pair<Predicates::Contraction::UseGateResidualCheck>(),
                     Base::template Pair<Predicates::Contraction::DataTypeEEqual>(),
                     Base::template Pair<Predicates::Contraction::UseScaleABCheck>(),
                     Base::template Pair<Predicates::Contraction::UseScaleCDCheck>(),
                     Base::template Pair<Predicates::Contraction::UseScaleAlphaVecCheck>(),
                     Base::template Pair<Predicates::Contraction::BiasDataTypeWhiteList>(),
                     Base::template Pair<Predicates::Contraction::BiasSrcWhiteList>(),
                     Base::template Pair<Predicates::Contraction::GateResidualDataTypeWhiteList>(),
                     Base::template Pair<Predicates::Contraction::SizeInRange>(),
                     Base::template Pair<Predicates::Contraction::Sparse>(),
                     Base::template Pair<Predicates::Contraction::MetadataLayout>(),
                     Base::template Pair<Predicates::Contraction::F32XdlMathOpEqual>(),
                     Base::template Pair<Predicates::Contraction::SupportDeviceUserArguments>(),
                     Base::template Pair<Predicates::Contraction::WorkgroupMappingXCCCheck>(),
                     Base::template Pair<Predicates::Contraction::SwizzleTensorA>(),
                     Base::template Pair<Predicates::Contraction::SwizzleTensorB>(),
                     Base::template Pair<Predicates::Contraction::FusedA2AEqual>(),
                     Base::template Pair<Predicates::Contraction::GemmA2AShape>(),
                     Base::template Pair<Predicates::Contraction::GemmRSShape>(),
                     Base::template Pair<Predicates::Contraction::A2AGemmShape>(),
                     Base::template Pair<Predicates::Contraction::MXBlockA>(),
                     Base::template Pair<Predicates::Contraction::MXBlockB>(),
                     Base::template Pair<Predicates::Contraction::MXBlockFreeA>(),
                     Base::template Pair<Predicates::Contraction::MXBlockFreeB>(),
                     Base::template Pair<Predicates::Contraction::DataTypeMXSA>(),
                     Base::template Pair<Predicates::Contraction::DataTypeMXSB>(),
                     Base::template Pair<Predicates::Contraction::ScaleBlockSizeA>(),
                     Base::template Pair<Predicates::Contraction::ScaleZeroPointA>(),
                     Base::template Pair<Predicates::Contraction::Int4EncodingA>(),
                     Base::template Pair<Predicates::Contraction::MXScaleFormatEquals>()});

                auto gmap = Generic::GetSubclasses();
                rv.insert(gmap.begin(), gmap.end());

                return rv;
            }
        };

        template <typename IO>
        using ContractionProblemPredicateSMT
            = SubclassMappingTraits<Predicates::Predicate<ContractionProblemGemm>, IO>;

        template <typename IO>
        const typename ContractionProblemPredicateSMT<IO>::SubclassMap
            SubclassMappingTraits<Predicates::Predicate<ContractionProblemGemm>, IO>::subclasses
            = ContractionProblemPredicateSMT<IO>::GetSubclasses();

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::Free0SizeMultiple, IO>
            : public AutoMappingTraits<Predicates::Contraction::Free0SizeMultiple, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::Free1SizeMultiple, IO>
            : public AutoMappingTraits<Predicates::Contraction::Free1SizeMultiple, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::BatchSizeMultiple, IO>
            : public AutoMappingTraits<Predicates::Contraction::BatchSizeMultiple, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::BatchSizeEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::BatchSizeEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::SynchronizerSizeCheck, IO>
            : public AutoMappingTraits<Predicates::Contraction::SynchronizerSizeCheck, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::BoundSizeMultiple, IO>
            : public AutoMappingTraits<Predicates::Contraction::BoundSizeMultiple, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::MaxProblemSizeGreaterThan, IO>
            : public AutoMappingTraits<Predicates::Contraction::MaxProblemSizeGreaterThan, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::LeadingFree0SizesGreaterOrEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::LeadingFree0SizesGreaterOrEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::LeadingFree1SizesGreaterOrEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::LeadingFree1SizesGreaterOrEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::SizeEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::SizeEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::SizeGreaterThan, IO>
            : public AutoMappingTraits<Predicates::Contraction::SizeGreaterThan, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::SizeLessThan, IO>
            : public AutoMappingTraits<Predicates::Contraction::SizeLessThan, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::SizeMultiple, IO>
            : public AutoMappingTraits<Predicates::Contraction::SizeMultiple, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::StrideAEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::StrideAEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::StrideBEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::StrideBEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::StrideAMultiple, IO>
            : public AutoMappingTraits<Predicates::Contraction::StrideAMultiple, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::StrideBMultiple, IO>
            : public AutoMappingTraits<Predicates::Contraction::StrideBMultiple, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::TensorBytesLessThan, IO>
            : public AutoMappingTraits<Predicates::Contraction::TensorBytesLessThan, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::WmmaHighPrecisionVariantEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::WmmaHighPrecisionVariantEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::MXScalesPreSwizzled, IO>
            : public AutoMappingTraits<Predicates::Contraction::MXScalesPreSwizzled, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::StrideCEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::StrideCEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::StrideDEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::StrideDEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::LDCEqualsLDD, IO>
            : public AutoMappingTraits<Predicates::Contraction::LDCEqualsLDD, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::CEqualsD, IO>
            : public AutoMappingTraits<Predicates::Contraction::CEqualsD, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::AIGreaterThanEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::AIGreaterThanEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::AILessThanEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::AILessThanEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::AmaxDCheck, IO>
            : public AutoMappingTraits<Predicates::Contraction::AmaxDCheck, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::PeerDCheck, IO>
            : public AutoMappingTraits<Predicates::Contraction::PeerDCheck, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::AlphaValue, IO>
            : public AutoMappingTraits<Predicates::Contraction::AlphaValue, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::BetaValue, IO>
            : public AutoMappingTraits<Predicates::Contraction::BetaValue, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::BetaZero, IO>
            : public AutoMappingTraits<Predicates::Contraction::BetaZero, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::BetaOne, IO>
            : public AutoMappingTraits<Predicates::Contraction::BetaOne, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::HighPrecisionAccumulateEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::HighPrecisionAccumulateEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::KernelLanguageCompatible, IO>
            : public AutoMappingTraits<Predicates::Contraction::KernelLanguageCompatible, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::DeterministicModeEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::DeterministicModeEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::TypesEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::TypesEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::OperationIdentifierEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::OperationIdentifierEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::Int4EncodingA, IO>
            : public AutoMappingTraits<Predicates::Contraction::Int4EncodingA, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::BufferLoadOffsetLimitCheck, IO>
            : public AutoMappingTraits<Predicates::Contraction::BufferLoadOffsetLimitCheck, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::BufferLoadOffsetLimitCheck_Beta, IO>
            : public AutoMappingTraits<Predicates::Contraction::BufferLoadOffsetLimitCheck_Beta, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::BufferStoreOffsetLimitCheck, IO>
            : public AutoMappingTraits<Predicates::Contraction::BufferStoreOffsetLimitCheck, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::GL2PrefetchSAddrOffsetLimitCheck, IO>
            : public AutoMappingTraits<Predicates::Contraction::GL2PrefetchSAddrOffsetLimitCheck,
                                       IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::BufferAddressingLimitCheck, IO>
            : public AutoMappingTraits<Predicates::Contraction::BufferAddressingLimitCheck, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::WorkgroupNumberCheck, IO>
            : public AutoMappingTraits<Predicates::Contraction::WorkgroupNumberCheck, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::PersistentKernelCheck, IO>
            : public AutoMappingTraits<Predicates::Contraction::PersistentKernelCheck, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::GlobalSplitUCheckMinK, IO>
            : public AutoMappingTraits<Predicates::Contraction::GlobalSplitUCheckMinK, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::CDStridesEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::CDStridesEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::StridedBatchedEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::StridedBatchedEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::GroupedGemmEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::GroupedGemmEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::CUEfficiency, IO>
            : public AutoMappingTraits<Predicates::Contraction::CUEfficiency, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::ExperimentalStreamK, IO>
            : public AutoMappingTraits<Predicates::Contraction::ExperimentalStreamK, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::ExperimentalMLP, IO>
            : public AutoMappingTraits<Predicates::Contraction::ExperimentalMLP, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::EqualityMatching, IO>
            : public AutoMappingTraits<Predicates::Contraction::EqualityMatching, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::RangeMatching, IO>
            : public AutoMappingTraits<Predicates::Contraction::RangeMatching, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::FreeSizeMatching, IO>
            : public AutoMappingTraits<Predicates::Contraction::FreeSizeMatching, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::PredictionMatching, IO>
            : public AutoMappingTraits<Predicates::Contraction::PredictionMatching, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::GridBasedMatching, IO>
            : public AutoMappingTraits<Predicates::Contraction::GridBasedMatching, IO>
        {
        };

        // The regions are stored under "value" and are optional: libraries written before
        // mesh regions existed carry a bare MeshBasedMatching, active everywhere.
        template <typename IO>
        struct MappingTraits<Predicates::Contraction::MeshBasedMatching, IO>
        {
            using iot        = IOTraits<IO>;
            using MeshRegion = Predicates::Contraction::MeshRegion;

            static void mapping(IO& io, Predicates::Contraction::MeshBasedMatching& pred)
            {
                // Rows go through variable-length vectors so a row of the wrong length is
                // reported instead of being zero-filled or written past the fixed array.
                // An empty default keeps a bare predicate bare when it is written back.
                std::vector<std::vector<int64_t>> const noRegions;
                std::vector<std::vector<int64_t>>       rows;

                if(iot::outputting(io))
                {
                    for(auto const& r : pred.regions)
                        rows.emplace_back(r.begin(), r.end());
                    iot::mapOptional(io, "value", rows, noRegions);
                    return;
                }

                iot::mapOptional(io, "value", rows, noRegions);

                std::vector<MeshRegion> regions;
                regions.reserve(rows.size());
                for(size_t i = 0; i < rows.size(); ++i)
                {
                    auto error = invalidRegion(rows[i]);
                    if(!error.empty())
                    {
                        iot::setError(io, concatenate("MeshBasedMatching region ", i, ": ", error));
                        return;
                    }
                    MeshRegion r;
                    std::copy(rows[i].begin(), rows[i].end(), r.begin());
                    regions.push_back(r);
                }
                pred.regions = std::move(regions);
            }

            /// Empty when row holds exactly eight bounds, each -1 (unbounded) or >= 0, with
            /// min <= max wherever both sides are bounded; otherwise the reason it does not.
            static std::string invalidRegion(std::vector<int64_t> const& row)
            {
                if(row.size() != std::tuple_size<MeshRegion>::value)
                    return concatenate("expected ",
                                       std::tuple_size<MeshRegion>::value,
                                       " bounds, got ",
                                       row.size());

                for(size_t d = 0; d < row.size(); d += 2)
                {
                    auto lo = row[d], hi = row[d + 1];
                    if(lo < -1 || hi < -1)
                        return concatenate("bound ", lo < -1 ? lo : hi, " is below -1");
                    if(lo != -1 && hi != -1 && lo > hi)
                        return concatenate("min ", lo, " exceeds max ", hi);
                }
                return {};
            }

            const static bool flow = true;
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::UseGradientEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::UseGradientEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::ActivationCheck, IO>
            : public AutoMappingTraits<Predicates::Contraction::ActivationCheck, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::BiasDataTypeWhiteList, IO>
            : public AutoMappingTraits<Predicates::Contraction::BiasDataTypeWhiteList, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::BiasSrcWhiteList, IO>
            : public AutoMappingTraits<Predicates::Contraction::BiasSrcWhiteList, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::GateResidualDataTypeWhiteList, IO>
            : public AutoMappingTraits<Predicates::Contraction::GateResidualDataTypeWhiteList, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::ActivationComputeTypeEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::ActivationComputeTypeEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::ActivationNoGuardEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::ActivationNoGuardEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::UseBiasCheck, IO>
            : public AutoMappingTraits<Predicates::Contraction::UseBiasCheck, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::UseGateResidualCheck, IO>
            : public AutoMappingTraits<Predicates::Contraction::UseGateResidualCheck, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::UseEEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::UseEEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::DataTypeEEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::DataTypeEEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::UseScaleABCheck, IO>
            : public AutoMappingTraits<Predicates::Contraction::UseScaleABCheck, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::UseScaleCDCheck, IO>
            : public AutoMappingTraits<Predicates::Contraction::UseScaleCDCheck, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::UseScaleAlphaVecCheck, IO>
            : public AutoMappingTraits<Predicates::Contraction::UseScaleAlphaVecCheck, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::ActivationEnumWhiteList, IO>
            : public AutoMappingTraits<Predicates::Contraction::ActivationEnumWhiteList, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::Range, IO>
        {
            using iot = IOTraits<IO>;
            static void mapping(IO& io, Predicates::Contraction::Range& range)
            {
                iot::mapOptional(io, "min", range.min);
                iot::mapOptional(io, "max", range.max);
            }

            const static bool flow = false;
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::SizeInRange, IO>
            : public AutoMappingTraits<Predicates::Contraction::SizeInRange, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::Sparse, IO>
            : public AutoMappingTraits<Predicates::Contraction::Sparse, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::MetadataLayout, IO>
            : public AutoMappingTraits<Predicates::Contraction::MetadataLayout, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::F32XdlMathOpEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::F32XdlMathOpEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::SwizzleTensorA, IO>
            : public AutoMappingTraits<Predicates::Contraction::SwizzleTensorA, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::SwizzleTensorB, IO>
            : public AutoMappingTraits<Predicates::Contraction::SwizzleTensorB, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::MXScaleFormatEquals, IO>
            : public AutoMappingTraits<Predicates::Contraction::MXScaleFormatEquals, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::FusedA2AEqual, IO>
            : public AutoMappingTraits<Predicates::Contraction::FusedA2AEqual, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::GemmA2AShape, IO>
            : public AutoMappingTraits<Predicates::Contraction::GemmA2AShape, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::GemmRSShape, IO>
            : public AutoMappingTraits<Predicates::Contraction::GemmRSShape, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::A2AGemmShape, IO>
            : public AutoMappingTraits<Predicates::Contraction::A2AGemmShape, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::SupportDeviceUserArguments, IO>
            : public AutoMappingTraits<Predicates::Contraction::SupportDeviceUserArguments, IO>
        {
        };

        template <typename IO>
        struct MappingTraits<Predicates::Contraction::WorkgroupMappingXCCCheck, IO>
            : public AutoMappingTraits<Predicates::Contraction::WorkgroupMappingXCCCheck, IO>
        {
        };
        template <typename IO>
        struct MappingTraits<Predicates::Contraction::MXBlockA, IO>
            : public AutoMappingTraits<Predicates::Contraction::MXBlockA, IO>
        {
        };
        template <typename IO>
        struct MappingTraits<Predicates::Contraction::MXBlockB, IO>
            : public AutoMappingTraits<Predicates::Contraction::MXBlockB, IO>
        {
        };
        template <typename IO>
        struct MappingTraits<Predicates::Contraction::ScaleBlockSizeA, IO>
            : public AutoMappingTraits<Predicates::Contraction::ScaleBlockSizeA, IO>
        {
        };
        template <typename IO>
        struct MappingTraits<Predicates::Contraction::ScaleZeroPointA, IO>
            : public AutoMappingTraits<Predicates::Contraction::ScaleZeroPointA, IO>
        {
        };
                template <typename IO>
        struct MappingTraits<Predicates::Contraction::MXBlockFreeA, IO>
            : public AutoMappingTraits<Predicates::Contraction::MXBlockFreeA, IO>
        {
        };
        template <typename IO>
        struct MappingTraits<Predicates::Contraction::MXBlockFreeB, IO>
            : public AutoMappingTraits<Predicates::Contraction::MXBlockFreeB, IO>
        {
        };
        template <typename IO>
        struct MappingTraits<Predicates::Contraction::DataTypeMXSA, IO>
            : public AutoMappingTraits<Predicates::Contraction::DataTypeMXSA, IO>
        {
        };
        template <typename IO>
        struct MappingTraits<Predicates::Contraction::DataTypeMXSB, IO>
            : public AutoMappingTraits<Predicates::Contraction::DataTypeMXSB, IO>
        {
        };
    } // namespace Serialization
} // namespace TensileLite
