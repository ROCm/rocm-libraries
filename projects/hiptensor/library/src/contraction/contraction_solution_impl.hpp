/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 *******************************************************************************/

#pragma once

#include <algorithm>
#include <numeric>
#include <optional>

#include "contraction_solution.hpp"
#include "hash.hpp"
#include "hiptensor_options.hpp"

namespace std
{
    template <>
    struct hash<hiptensor::ContractionSolution>
    {
        size_t operator()(hiptensor::ContractionSolution const& s) const noexcept
        {
            return hash<hiptensor::ContractionSolutionParams>{}(*s.params());
        }
    };
}

namespace hiptensor
{
    // Reorders the modes of A, B, D and E into the M, N and K groups of the CK kernels, or returns
    // nothing if the kernels cannot address them.
    std::optional<std::array<std::vector<std::size_t>, 8>>
        normalizeTensorModes(std::vector<std::size_t> const& a_ms_ks_lengths,
                             std::vector<std::size_t> const& a_ms_ks_strides,
                             std::vector<int32_t> const&     a_ms_ks_modes,
                             std::vector<std::size_t> const& b_ns_ks_lengths,
                             std::vector<std::size_t> const& b_ns_ks_strides,
                             std::vector<int32_t> const&     b_ns_ks_modes,
                             std::vector<std::size_t> const& ds_ms_ns_lengths,
                             std::vector<std::size_t> const& ds_ms_ns_strides,
                             std::vector<int32_t> const&     ds_ms_ns_modes,
                             std::vector<std::size_t> const& e_ms_ns_lengths,
                             std::vector<std::size_t> const& e_ms_ns_strides,
                             std::vector<int32_t> const&     e_ms_ns_modes);

    // True if the (normalized) tensor is packed column-major, ignoring unit-length modes.
    bool isPackedColMajorLayout(std::vector<std::size_t> const& strides,
                                std::vector<std::size_t> const& lengths);
    std::vector<std::size_t>
        applyCKColMajorStridesOptimizationForContraction(std::vector<std::size_t> const& lengths);

    template <typename DeviceOp, typename Enabler = void>
    class ContractionSolutionImpl;

    template <typename DeviceOp>
    class ContractionSolutionImpl<
        DeviceOp,
        std::enable_if_t<(std::is_same_v<typename MetaTraits<DeviceOp>::CDEOp,
                                         ck::tensor_operation::element_wise::Bilinear>)
                         || (std::is_same_v<typename MetaTraits<DeviceOp>::CDEOp,
                                            ck::tensor_operation::element_wise::BilinearUnary>)
                         || (std::is_same_v<typename MetaTraits<DeviceOp>::CDEOp,
                                            ck::tensor_operation::element_wise::BilinearComplex>)>>
        : public ContractionSolution
    {
    public:
        ContractionSolutionImpl(std::unique_ptr<DeviceOp>&& deviceOp)
            : ContractionSolution(std::move(deviceOp),
                                  std::make_unique<ContractionSolutionParamsImpl<DeviceOp>>())
        {
        }

        ContractionArgs makeArgs(void const*                alpha,
                                 void const*                A,
                                 void const*                B,
                                 void const*                beta,
                                 void const*                D,
                                 void*                      E,
                                 std::vector<std::size_t>   a_ms_ks_lengths,
                                 std::vector<std::size_t>   a_ms_ks_strides,
                                 std::vector<int32_t>       a_ms_ks_modes,
                                 std::vector<std::size_t>   b_ns_ks_lengths,
                                 std::vector<std::size_t>   b_ns_ks_strides,
                                 std::vector<int32_t>       b_ns_ks_modes,
                                 std::vector<std::size_t>   ds_ms_ns_lengths,
                                 std::vector<std::size_t>   ds_ms_ns_strides,
                                 std::vector<int32_t>       ds_ms_ns_modes,
                                 std::vector<std::size_t>   e_ms_ns_lengths,
                                 std::vector<std::size_t>   e_ms_ns_strides,
                                 std::vector<int32_t>       e_ms_ns_modes,
                                 ContractionUnaryOps const& unaryOps,
                                 void*                      workspacePtr) const override
        {
            using Base   = ContractionSolution;
            using Traits = MetaTraits<DeviceOp>;

            ContractionArgs args;

            // Promote to derived class for necessary functions such as
            // MakeArgumentPointer and MakeInvokerPointer.
            auto* deviceOp = dynamic_cast<DeviceOp*>(Base::mDeviceOp.get());

            // Note: CK ALWAYS uses float for alpha / beta in contraction multipleD
            ScalarData alphaF;
            ScalarData betaF;

            if(alpha != nullptr)
            {
                alphaF = hiptensor::readVal<ScalarData>(
                    alpha,
                    convertToComputeType(HipTensorDataType_v<typename Traits::ComputeDataT>));
            }
            if(beta != nullptr)
            {
                betaF = hiptensor::readVal<ScalarData>(
                    beta, convertToComputeType(HipTensorDataType_v<typename Traits::ComputeDataT>));
            }

            auto normal = normalizeTensorModes(a_ms_ks_lengths,
                                               a_ms_ks_strides,
                                               a_ms_ks_modes,
                                               b_ns_ks_lengths,
                                               b_ns_ks_strides,
                                               b_ns_ks_modes,
                                               ds_ms_ns_lengths,
                                               ds_ms_ns_strides,
                                               ds_ms_ns_modes,
                                               e_ms_ns_lengths,
                                               e_ms_ns_strides,
                                               e_ms_ns_modes);
            if(!normal)
            {
                return {};
            }
            auto& [normal_a_ms_ks_lengths,
                   normal_a_ms_ks_strides,
                   normal_b_ns_ks_lengths,
                   normal_b_ns_ks_strides,
                   normal_ds_ms_ns_lengths,
                   normal_ds_ms_ns_strides,
                   normal_e_ms_ns_lengths,
                   normal_e_ms_ns_strides]
                = *normal;

            // CK has its own format for indices...
            auto toCKVec = [](std::vector<size_t> const& v) {
                return std::vector<ck::index_t>(v.begin(), v.end());
            };

            // The CK ColMajor strides relabel the indices of every mode group, which gives
            // the same result only when all tensors are relabeled together: apply them
            // only if every tensor is packed column-major in its normalized mode order.
            if(isPackedColMajorLayout(normal_a_ms_ks_strides, normal_a_ms_ks_lengths)
               && isPackedColMajorLayout(normal_b_ns_ks_strides, normal_b_ns_ks_lengths)
               && isPackedColMajorLayout(normal_ds_ms_ns_strides, normal_ds_ms_ns_lengths)
               && isPackedColMajorLayout(normal_e_ms_ns_strides, normal_e_ms_ns_lengths))
            {
                normal_a_ms_ks_strides
                    = applyCKColMajorStridesOptimizationForContraction(normal_a_ms_ks_lengths);
                normal_b_ns_ks_strides
                    = applyCKColMajorStridesOptimizationForContraction(normal_b_ns_ks_lengths);
                normal_ds_ms_ns_strides
                    = applyCKColMajorStridesOptimizationForContraction(normal_ds_ms_ns_lengths);
                normal_e_ms_ns_strides
                    = applyCKColMajorStridesOptimizationForContraction(normal_e_ms_ns_lengths);
            }

            // Initialize the argument pointer
            if constexpr(std::is_same_v<typename Traits::AOp, ck::tensor_operation::element_wise::PassThrough> 
                      && std::is_same_v<typename Traits::BOp, ck::tensor_operation::element_wise::PassThrough> 
                      &&(std::is_same_v<typename Traits::CDEOp, ck::tensor_operation::element_wise::Bilinear> || std::is_same_v<typename Traits::CDEOp, ck::tensor_operation::element_wise::BilinearComplex>))
            {
                args.mInvokerArgPtr = std::move(deviceOp->MakeArgumentPointer(
                    A,
                    B,
                    std::array<const void*, 1>{D},
                    E,
                    toCKVec(normal_a_ms_ks_lengths),
                    toCKVec(normal_a_ms_ks_strides),
                    toCKVec(normal_b_ns_ks_lengths),
                    toCKVec(normal_b_ns_ks_strides),
                    std::array<std::vector<ck::index_t>, 1>{toCKVec(normal_ds_ms_ns_lengths)},
                    std::array<std::vector<ck::index_t>, 1>{toCKVec(normal_ds_ms_ns_strides)},
                    toCKVec(normal_e_ms_ns_lengths),
                    toCKVec(normal_e_ms_ns_strides),
                    typename Traits::AOp{},
                    typename Traits::BOp{},
                    typename Traits::CDEOp(alphaF, betaF)));
            }
            else
            {
                args.mInvokerArgPtr = std::move(deviceOp->MakeArgumentPointer(
                    A,
                    B,
                    std::array<const void*, 1>{D},
                    E,
                    toCKVec(normal_a_ms_ks_lengths),
                    toCKVec(normal_a_ms_ks_strides),
                    toCKVec(normal_b_ns_ks_lengths),
                    toCKVec(normal_b_ns_ks_strides),
                    std::array<std::vector<ck::index_t>, 1>{toCKVec(normal_ds_ms_ns_lengths)},
                    std::array<std::vector<ck::index_t>, 1>{toCKVec(normal_ds_ms_ns_strides)},
                    toCKVec(normal_e_ms_ns_lengths),
                    toCKVec(normal_e_ms_ns_strides),
                    typename Traits::AOp{unaryOps.opA},
                    typename Traits::BOp{unaryOps.opB},
                    typename Traits::CDEOp{
                        ck::tensor_operation::element_wise::Bilinear{alphaF, betaF},
                        ck::tensor_operation::element_wise::HiptensorUnaryOp{unaryOps.opC}}));
            }

            // Attach the workspace pointer
            deviceOp->SetWorkSpacePointer(args.mInvokerArgPtr.get(), workspacePtr);

            // Initialize the invoker
            args.mInvokerPtr = std::move(deviceOp->MakeInvokerPointer());

            // Fill problem metrics
            args.mMetrics.mM = std::accumulate(normal_a_ms_ks_lengths.begin(),
                                               normal_a_ms_ks_lengths.begin() + MaxNumDimsM,
                                               ck::index_t{1},
                                               std::multiplies<ck::index_t>{});

            args.mMetrics.mN = std::accumulate(normal_b_ns_ks_lengths.begin(),
                                               normal_b_ns_ks_lengths.begin() + MaxNumDimsN,
                                               ck::index_t{1},
                                               std::multiplies<ck::index_t>{});

            args.mMetrics.mK = std::accumulate(normal_a_ms_ks_lengths.begin() + MaxNumDimsM,
                                               normal_a_ms_ks_lengths.end(),
                                               ck::index_t{1},
                                               std::multiplies<ck::index_t>{});

            // Byte count
            args.mMetrics.mBytes
                = sizeof(typename Traits::ADataT) * args.mMetrics.mM * args.mMetrics.mK
                  + sizeof(typename Traits::BDataT) * args.mMetrics.mK * args.mMetrics.mN
                  + sizeof(typename Traits::DDataT) * args.mMetrics.mM * args.mMetrics.mN
                  + sizeof(typename Traits::EDataT) * args.mMetrics.mM * args.mMetrics.mN;

            // Arg test
            args.mValid = deviceOp->IsSupportedArgument(args.mInvokerArgPtr.get());

            if(!args.mValid)
            {
                return {};
            }

            args.mMetrics.mWorkspaceSize = deviceOp->GetWorkSpaceSize(args.mInvokerArgPtr.get());

            return args;
        }
    };

    template <typename DeviceOp>
    class ContractionSolutionImpl<
        DeviceOp,
        std::enable_if_t<(std::is_same_v<typename MetaTraits<DeviceOp>::CDEOp,
                                         ck::tensor_operation::element_wise::Scale>)
                         || (std::is_same_v<typename MetaTraits<DeviceOp>::CDEOp,
                                            ck::tensor_operation::element_wise::ScaleComplex>)>>
        : public ContractionSolution
    {
    public:
        ContractionSolutionImpl(std::unique_ptr<DeviceOp>&& deviceOp)
            : ContractionSolution(std::move(deviceOp),
                                  std::make_unique<ContractionSolutionParamsImpl<DeviceOp>>())
        {
        }

        ContractionArgs makeArgs(void const*                alpha,
                                 void const*                A,
                                 void const*                B,
                                 void const*                beta,
                                 void const*                D,
                                 void*                      E,
                                 std::vector<std::size_t>   a_ms_ks_lengths,
                                 std::vector<std::size_t>   a_ms_ks_strides,
                                 std::vector<int32_t>       a_ms_ks_modes,
                                 std::vector<std::size_t>   b_ns_ks_lengths,
                                 std::vector<std::size_t>   b_ns_ks_strides,
                                 std::vector<int32_t>       b_ns_ks_modes,
                                 std::vector<std::size_t>   ds_ms_ns_lengths,
                                 std::vector<std::size_t>   ds_ms_ns_strides,
                                 std::vector<int32_t>       ds_ms_ns_modes,
                                 std::vector<std::size_t>   e_ms_ns_lengths,
                                 std::vector<std::size_t>   e_ms_ns_strides,
                                 std::vector<int32_t>       e_ms_ns_modes,
                                 ContractionUnaryOps const& unaryOps,
                                 void*                      workspacePtr) const override
        {
            using Base   = ContractionSolution;
            using Traits = MetaTraits<DeviceOp>;

            ContractionArgs args;

            // Promote to derived class for necessary functions such as
            // MakeArgumentPointer and MakeInvokerPointer.
            auto* deviceOp = dynamic_cast<DeviceOp*>(Base::mDeviceOp.get());

            // Note: CK ALWAYS uses float for alpha / beta in contraction multipleD
            ScalarData alphaF;

            if(alpha != nullptr)
            {
                alphaF = hiptensor::readVal<ScalarData>(
                    alpha,
                    convertToComputeType(HipTensorDataType_v<typename Traits::ComputeDataT>));
            }

            auto normal = normalizeTensorModes(a_ms_ks_lengths,
                                               a_ms_ks_strides,
                                               a_ms_ks_modes,
                                               b_ns_ks_lengths,
                                               b_ns_ks_strides,
                                               b_ns_ks_modes,
                                               {},
                                               {},
                                               {},
                                               e_ms_ns_lengths,
                                               e_ms_ns_strides,
                                               e_ms_ns_modes);
            if(!normal)
            {
                return {};
            }
            auto& [normal_a_ms_ks_lengths,
                   normal_a_ms_ks_strides,
                   normal_b_ns_ks_lengths,
                   normal_b_ns_ks_strides,
                   _1,
                   _2,
                   normal_e_ms_ns_lengths,
                   normal_e_ms_ns_strides]
                = *normal;

            // CK has its own format for indices...
            auto toCKVec = [](std::vector<size_t> const& v) {
                return std::vector<ck::index_t>(v.begin(), v.end());
            };

            // The CK ColMajor strides relabel the indices of every mode group, which gives
            // the same result only when all tensors are relabeled together: apply them
            // only if every tensor is packed column-major in its normalized mode order.
            if(isPackedColMajorLayout(normal_a_ms_ks_strides, normal_a_ms_ks_lengths)
               && isPackedColMajorLayout(normal_b_ns_ks_strides, normal_b_ns_ks_lengths)
               && isPackedColMajorLayout(normal_e_ms_ns_strides, normal_e_ms_ns_lengths))
            {
                normal_a_ms_ks_strides
                    = applyCKColMajorStridesOptimizationForContraction(normal_a_ms_ks_lengths);
                normal_b_ns_ks_strides
                    = applyCKColMajorStridesOptimizationForContraction(normal_b_ns_ks_lengths);
                normal_e_ms_ns_strides
                    = applyCKColMajorStridesOptimizationForContraction(normal_e_ms_ns_lengths);
            }

            // Initialize the argument pointer
            if constexpr(
                std::is_same_v<
                    typename Traits::AOp,
                    ck::tensor_operation::element_wise::
                        PassThrough> && std::is_same_v<typename Traits::BOp, ck::tensor_operation::element_wise::PassThrough>)
            {
                args.mInvokerArgPtr = std::move(
                    deviceOp->MakeArgumentPointer(A,
                                                  B,
                                                  std::array<const void*, 0>{},
                                                  E,
                                                  toCKVec(normal_a_ms_ks_lengths),
                                                  toCKVec(normal_a_ms_ks_strides),
                                                  toCKVec(normal_b_ns_ks_lengths),
                                                  toCKVec(normal_b_ns_ks_strides),
                                                  std::array<std::vector<ck::index_t>, 0>{},
                                                  std::array<std::vector<ck::index_t>, 0>{},
                                                  toCKVec(normal_e_ms_ns_lengths),
                                                  toCKVec(normal_e_ms_ns_strides),
                                                  typename Traits::AOp{},
                                                  typename Traits::BOp{},
                                                  typename Traits::CDEOp(alphaF)));
            }
            else
            {
                args.mInvokerArgPtr = std::move(
                    deviceOp->MakeArgumentPointer(A,
                                                  B,
                                                  std::array<const void*, 0>{},
                                                  E,
                                                  toCKVec(normal_a_ms_ks_lengths),
                                                  toCKVec(normal_a_ms_ks_strides),
                                                  toCKVec(normal_b_ns_ks_lengths),
                                                  toCKVec(normal_b_ns_ks_strides),
                                                  std::array<std::vector<ck::index_t>, 0>{},
                                                  std::array<std::vector<ck::index_t>, 0>{},
                                                  toCKVec(normal_e_ms_ns_lengths),
                                                  toCKVec(normal_e_ms_ns_strides),
                                                  typename Traits::AOp{unaryOps.opA},
                                                  typename Traits::BOp{unaryOps.opB},
                                                  typename Traits::CDEOp(alphaF)));
            }

            // Attach the workspace pointer
            deviceOp->SetWorkSpacePointer(args.mInvokerArgPtr.get(), workspacePtr);

            // Initialize the invoker
            args.mInvokerPtr = std::move(deviceOp->MakeInvokerPointer());

            // Fill problem metrics
            args.mMetrics.mM = std::accumulate(normal_a_ms_ks_lengths.begin(),
                                               normal_a_ms_ks_lengths.begin() + MaxNumDimsM,
                                               ck::index_t{1},
                                               std::multiplies<ck::index_t>{});

            args.mMetrics.mN = std::accumulate(normal_b_ns_ks_lengths.begin(),
                                               normal_b_ns_ks_lengths.begin() + MaxNumDimsN,
                                               ck::index_t{1},
                                               std::multiplies<ck::index_t>{});

            args.mMetrics.mK = std::accumulate(normal_a_ms_ks_lengths.begin() + MaxNumDimsM,
                                               normal_a_ms_ks_lengths.end(),
                                               ck::index_t{1},
                                               std::multiplies<ck::index_t>{});

            // Byte count
            args.mMetrics.mBytes
                = sizeof(typename Traits::ADataT) * args.mMetrics.mM * args.mMetrics.mK
                  + sizeof(typename Traits::BDataT) * args.mMetrics.mK * args.mMetrics.mN
                  + sizeof(typename Traits::EDataT) * args.mMetrics.mM * args.mMetrics.mN;

            // Arg test
            args.mValid = deviceOp->IsSupportedArgument(args.mInvokerArgPtr.get());

            if(!args.mValid)
            {
                return {};
            }

            args.mMetrics.mWorkspaceSize = deviceOp->GetWorkSpaceSize(args.mInvokerArgPtr.get());

            return args;
        }
    };

    template <ck::index_t NumDimM,
              ck::index_t NumDimN,
              ck::index_t NumDimK,
              typename ADataType,
              typename BDataType,
              typename DsDataType,
              typename EDataType,
              typename AElementwiseOperation,
              typename BElementwiseOperation,
              typename CDEElementwiseOperation,
              typename ComputeDataType = ADataType>
    std::vector<std::unique_ptr<hiptensor::ContractionSolution>> enumerateContractionSolutions()
    {
        using ContractionOp
            = ck::tensor_operation::device::DeviceContractionMultipleD<NumDimM,
                                                                       NumDimN,
                                                                       NumDimK,
                                                                       ADataType,
                                                                       BDataType,
                                                                       DsDataType,
                                                                       EDataType,
                                                                       AElementwiseOperation,
                                                                       BElementwiseOperation,
                                                                       CDEElementwiseOperation,
                                                                       ComputeDataType>;

        using Factory
            = ck::tensor_operation::device::instance::DeviceOperationInstanceFactory<ContractionOp>;

        std::vector<std::unique_ptr<ContractionSolution>> result;
        for(auto& opPtr : Factory::GetInstances())
        {
            result.push_back(
                std::make_unique<ContractionSolutionImpl<ContractionOp>>(std::move(opPtr)));
        }
        return result;
    }

} // namespace hiptensor
