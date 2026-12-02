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

#include "DataInitialization.hpp"
#include "SwizzleStaging.hpp"

#include "Utility.hpp"
#include <TensileLite/Client/hostnumerics/DataInitializationHelpers.hpp>
#include <TensileLite/Client/hostnumerics/HostNumericsBridge.hpp>
#include <roc/hostnumerics/amd_gpu_layout/mx.hpp>
// #include "DataInitializationTyped.hpp"

#include <Tensile/Utils.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <functional>
#include <hip/hip_runtime.h>
#include <iostream>
#include <map>
#include <numeric>
#include <span>

namespace TensileLite
{
    namespace Client
    {
        // Each rotating copy starts on a 256-byte boundary.
        static size_t rotatingBytes(size_t bytes)
        {
            return RoundUpToMultiple<size_t>(bytes, 256);
        }

        const roc::hostnumerics::Permutation unrollMajorMXSwizzlePermutation{0, 2, 1, 3};
        const roc::hostnumerics::Permutation tiledMajorMXSwizzlePermutation{0, 1, 3, 2};

        enum class SwizzleTensorKind
        {
            Data,
            MXScale,
        };

        roc::hostnumerics::ScalarType swizzleScalarType(rocisa::DataType  dataType,
                                                        SwizzleTensorKind kind)
        {
            using roc::hostnumerics::ScalarType;

            switch(dataType)
            {
            case rocisa::DataType::E8:
                // TensileLite E8 assigns numeric zero to raw 0x00, unlike OCP E8M0.
                return ScalarType::UInt8;
            case rocisa::DataType::Float8BFloat8_fnuz:
            case rocisa::DataType::BFloat8Float8_fnuz:
            case rocisa::DataType::Float8BFloat8:
            case rocisa::DataType::BFloat8Float8:
                // A mixed product tag selects an operand interpretation, not one scalar encoding.
                return ScalarType::UInt8;
            default:
                return kind == SwizzleTensorKind::MXScale ? toHostNumericsMxScaleType(dataType)
                                                          : toHostNumericsScalarType(dataType);
            }
        }

        roc::hostnumerics::Tensor makeSwizzleTensor(rocisa::DataType         dataType,
                                                    SwizzleTensorKind        kind,
                                                    roc::hostnumerics::Shape shape,
                                                    const void*              source)
        {
            using roc::hostnumerics::Layout;
            using roc::hostnumerics::ScalarType;
            using roc::hostnumerics::storageBytesForLayout;
            using roc::hostnumerics::Tensor;

            const ScalarType type   = swizzleScalarType(dataType, kind);
            Layout           layout = Layout::contiguousLastDimensionFastest(shape);
            const size_t     bytes  = storageBytesForLayout(type, layout);
            if(source == nullptr && bytes != 0)
                throw std::invalid_argument("Cannot swizzle a null tensor buffer.");

            return Tensor::copyEncodedBackingStorage(
                type,
                std::move(layout),
                std::span<const std::byte>(static_cast<const std::byte*>(source), bytes));
        }

        void* copySwizzleTensor(const TensorDescriptor&          descriptor,
                                void*                            destination,
                                const roc::hostnumerics::Tensor& source,
                                hipMemcpyKind                    kind)
        {
            const size_t bytes
                = roc::hostnumerics::storageBytesForLayout(source.type(), source.layout());
            const auto storage = source.rawEncodedBackingStorage();
            if(storage.size() != bytes)
                throw std::runtime_error("Swizzled tensor has an unexpected storage byte count.");
            if(destination == nullptr && bytes != 0)
            {
                std::stringstream message;
                message << "Cannot copy swizzled tensor " << descriptor.getName()
                        << " to a null destination.";
                throw std::runtime_error(message.str());
            }
            if(bytes != 0)
                HIP_CHECK_EXC(hipMemcpy(destination, storage.data(), bytes, kind));
            return destination;
        }

        std::string ToString(InitMode mode)
        {
            switch(mode)
            {
            case InitMode::Zero:
                return "Zero";
            case InitMode::One:
                return "One";
            case InitMode::Two:
                return "Two";
            case InitMode::Random:
                return "Random";
            case InitMode::NaN:
                return "NaN";
            case InitMode::Inf:
                return "Inf";
            case InitMode::BadInput:
                return "BadInput";
            case InitMode::BadOutput:
                return "BadOutput";
            case InitMode::SerialIdx:
                return "SerialIdx";
            case InitMode::SerialDim0:
                return "SerialDim0";
            case InitMode::SerialDim1:
                return "SerialDim1";
            case InitMode::Identity:
                return "Identity";
            case InitMode::TrigSin:
                return "TrigSin";
            case InitMode::TrigCos:
                return "TrigCos";
            case InitMode::TrigAbsSin:
                return "TrigAbsSin";
            case InitMode::TrigAbsCos:
                return "TrigAbsCos";
            case InitMode::RandomNarrow:
                return "RandomNarrow";
            case InitMode::NegOne:
                return "NegOne";
            case InitMode::Max:
                return "Max";
            case InitMode::DenormMin:
                return "DenormMin";
            case InitMode::DenormMax:
                return "DenormMax";
            case InitMode::RandomNegPosLimited:
                return "RandomNegPosLimited";
            case InitMode::Free:
                return "Free";
            case InitMode::TrigIndSin:
                return "TrigIndSin";
            case InitMode::TrigIndCos:
                return "TrigIndCos";
            case InitMode::TrigIndAbsSin:
                return "TrigIndAbsSin";
            case InitMode::TrigIndAbsCos:
                return "TrigIndAbsCos";
            case InitMode::UniformLowPrecision:
                return "UniformLowPrecision";

            case InitMode::Maf2_0:
                return "Maf2_0";
            case InitMode::Maf2_0UnitScale:
                return "Maf2_0UnitScale";
            case InitMode::Maf1_0:
                return "Maf1_0";
            case InitMode::Count:
                break;
            }

            throw std::runtime_error(
                concatenate("Invalid InitMode value: ", static_cast<int>(mode)));
        }

        std::ostream& operator<<(std::ostream& stream, InitMode const& mode)
        {
            return stream << ToString(mode);
        }

        std::istream& operator>>(std::istream& stream, InitMode& mode)
        {
            std::string strValue;
            stream >> strValue;

            if(strValue == ToString(InitMode::Zero))
                mode = InitMode::Zero;
            else if(strValue == ToString(InitMode::One))
                mode = InitMode::One;
            else if(strValue == ToString(InitMode::Two))
                mode = InitMode::Two;
            else if(strValue == ToString(InitMode::Random))
                mode = InitMode::Random;
            else if(strValue == ToString(InitMode::NaN))
                mode = InitMode::NaN;
            else if(strValue == ToString(InitMode::Inf))
                mode = InitMode::Inf;
            else if(strValue == ToString(InitMode::BadInput))
                mode = InitMode::BadInput;
            else if(strValue == ToString(InitMode::BadOutput))
                mode = InitMode::BadOutput;
            else if(strValue == ToString(InitMode::SerialIdx))
                mode = InitMode::SerialIdx;
            else if(strValue == ToString(InitMode::SerialDim0))
                mode = InitMode::SerialDim0;
            else if(strValue == ToString(InitMode::SerialDim1))
                mode = InitMode::SerialDim1;
            else if(strValue == ToString(InitMode::Identity))
                mode = InitMode::Identity;
            else if(strValue == ToString(InitMode::TrigSin))
                mode = InitMode::TrigSin;
            else if(strValue == ToString(InitMode::TrigCos))
                mode = InitMode::TrigCos;
            else if(strValue == ToString(InitMode::TrigAbsSin))
                mode = InitMode::TrigAbsSin;
            else if(strValue == ToString(InitMode::TrigAbsCos))
                mode = InitMode::TrigAbsCos;
            else if(strValue == ToString(InitMode::RandomNarrow))
                mode = InitMode::RandomNarrow;
            else if(strValue == ToString(InitMode::NegOne))
                mode = InitMode::NegOne;
            else if(strValue == ToString(InitMode::Max))
                mode = InitMode::Max;
            else if(strValue == ToString(InitMode::DenormMin))
                mode = InitMode::DenormMin;
            else if(strValue == ToString(InitMode::DenormMax))
                mode = InitMode::DenormMax;
            else if(strValue == ToString(InitMode::RandomNegPosLimited))
                mode = InitMode::RandomNegPosLimited;
            else if(strValue == ToString(InitMode::TrigIndSin))
                mode = InitMode::TrigIndSin;
            else if(strValue == ToString(InitMode::TrigIndCos))
                mode = InitMode::TrigIndCos;
            else if(strValue == ToString(InitMode::TrigIndAbsSin))
                mode = InitMode::TrigIndAbsSin;
            else if(strValue == ToString(InitMode::TrigIndAbsCos))
                mode = InitMode::TrigIndAbsCos;
            else if(strValue == ToString(InitMode::UniformLowPrecision))
                mode = InitMode::UniformLowPrecision;
            else if((strValue == "Maf2_0" || strValue == "maf2_0"))
                mode = InitMode::Maf2_0;
            else if((strValue == "Maf2_0UnitScale" || strValue == "maf2_0_unit_scale"))
                mode = InitMode::Maf2_0UnitScale;
            else if((strValue == "Maf1_0" || strValue == "maf1_0"))
                mode = InitMode::Maf1_0;
            else if(std::all_of(strValue.begin(), strValue.end(), isdigit))
            {
                int value = atoi(strValue.c_str());
                if(value >= 0 && value < static_cast<int>(InitMode::Count))
                    mode = static_cast<InitMode>(value);
                else
                    throw std::runtime_error(
                        concatenate("Can't convert ", strValue, " to InitMode."));
            }
            else
            {
                throw std::runtime_error(concatenate("Can't convert ", strValue, " to InitMode."));
            }

            return stream;
        }

        std::ostream& operator<<(std::ostream& stream, BoundsCheckMode const& mode)
        {
            std::string strValue;

            if(mode == BoundsCheckMode::Disable)
                strValue = "Disable";
            else if(mode == BoundsCheckMode::NaN)
                strValue = "NaN";
            else if(mode == BoundsCheckMode::GuardPageFront)
                strValue = "GuardPageFront";
            else if(mode == BoundsCheckMode::GuardPageBack)
                strValue = "GuardPageBack";
            else if(mode == BoundsCheckMode::GuardPageAll)
                strValue = "GuardPageAll";
            else
                throw std::runtime_error(
                    concatenate("Invalid BoundsCheckMode value: ", static_cast<int>(mode)));

            return stream << strValue;
        }

        std::istream& operator>>(std::istream& stream, BoundsCheckMode& mode)
        {
            std::string strValue;
            stream >> strValue;

            if(strValue == "Disable")
                mode = BoundsCheckMode::Disable;
            else if(strValue == "NaN")
                mode = BoundsCheckMode::NaN;
            else if(strValue == "GuardPageFront")
                mode = BoundsCheckMode::GuardPageFront;
            else if(strValue == "GuardPageBack")
                mode = BoundsCheckMode::GuardPageBack;
            else if(strValue == "GuardPageAll")
                mode = BoundsCheckMode::GuardPageAll;
            else if(std::all_of(strValue.begin(), strValue.end(), isdigit))
            {
                int value = atoi(strValue.c_str());
                if(value >= 0 && value < static_cast<int>(BoundsCheckMode::MaxMode))
                    mode = static_cast<BoundsCheckMode>(value);
                else
                    throw std::runtime_error(
                        concatenate("Can't convert ", strValue, " to BoundsCheckMode."));
            }
            else
            {
                throw std::runtime_error(
                    concatenate("Can't convert ", strValue, " to BoundsCheckMode."));
            }

            return stream;
        }

        template <typename T>
        std::shared_ptr<T> allocNewGPUBuffer(const char* title, size_t size)
        {
            static const int sizew = 10;
            T*               ptr   = nullptr;
            HIP_CHECK_EXC(hipMalloc(&ptr, size));
            auto p = std::shared_ptr<T>(ptr, hipFree);
            if(Debug::Instance().printTensorInfo())
                std::cout << "info: allocate " << title << " " << std::setw(sizew) << size
                          << " bytes at " << static_cast<void*>(ptr) << "\n";
            return p;
        }

        std::vector<uint8_t*> DataInitialization::batchedPointers(BatchedPointersKey const& key)
        {
            std::vector<size_t>   coord(key.batchSizes.size(), 0);
            auto                  count = CoordCount(key.batchSizes.begin(), key.batchSizes.end());
            std::vector<uint8_t*> pointers(count);
            for(size_t idx = 0; idx < count; idx++)
            {
                CoordNumbered(
                    idx, coord.begin(), coord.end(), key.batchSizes.begin(), key.batchSizes.end());
                pointers[idx] = key.base;
                for(size_t i = 0; i < key.batchSizes.size(); i++)
                {
                    pointers[idx] += coord[i] * key.batchStrides[i] * key.elementBytes;
                }
            }
            return pointers;
        }

        void* copyBadInputBuffers(const TensorDescriptor& descriptor,
                                  void*                   dst,
                                  void*                   src,
                                  void*                   bad,
                                  size_t                  totalElements,
                                  hipMemcpyKind           kind)
        {
            // Fill padding and stride holes before copying the logical tensor.
            HIP_CHECK_EXC(
                hipMemcpy(dst,
                          bad,
                          multiplyElementSize(totalElements,
                                              DataTypeInfo::Get(descriptor.dataType()).elementSize),
                          kind));
            ptrdiff_t dPadding = totalElements - descriptor.totalAllocatedElements();
            dPadding           = multiplyElementSize(dPadding, descriptor.elementBytes());

            // Ensure dPadding/2 is properly aligned for the element type
            // Round dPadding to multiple of (2 * ceil(elementBytes)) to ensure:
            // 1. dPadding is even (so dPadding/2 is a whole number)
            // 2. dPadding/2 is aligned to element boundaries
            float  elementBytes = descriptor.elementBytes();
            size_t alignmentBytes
                = 2 * static_cast<size_t>(std::ceil(std::max(1.0f, elementBytes)));
            dPadding = (dPadding / alignmentBytes) * alignmentBytes;

            void* dstOffset = (void*)((uint8_t*)dst + dPadding / 2);
            TensileLite::hip::CopyTensorVoid(dstOffset, src, descriptor, kind);
            return dstOffset;
        }

        void* copyNaNInputBuffers(const TensorDescriptor& descriptor,
                                  void*                   dst,
                                  void*                   src,
                                  size_t                  totalElements,
                                  hipMemcpyKind           kind,
                                  ptrdiff_t               customPadding = -1)
        {
            const ptrdiff_t dPadding = (customPadding == -1)
                                           ? totalElements - descriptor.totalAllocatedElements()
                                           : customPadding;
            const size_t    numElementsToCopy
                = (customPadding == -1) ? descriptor.totalAllocatedElements()
                                        : (descriptor.totalAllocatedElements() + customPadding);
            uint8_t* dstOffset
                = (uint8_t*)dst + multiplyElementSize(dPadding, descriptor.elementBytes());
            HIP_CHECK_EXC(
                hipMemcpy(dstOffset,
                          src,
                          multiplyElementSize(numElementsToCopy, descriptor.elementBytes()),
                          kind));
            return dstOffset;
        }

        void* copyInputBuffers(const TensorDescriptor& descriptor,
                               void*                   dst,
                               void*                   src,
                               size_t                  totalElements,
                               hipMemcpyKind           kind)
        {
            // If we have elements to copy, pointers must be valid
            // Null pointers with non-zero totalElements indicates a bug upstream (allocation logic)
            if(totalElements > 0 && (dst == nullptr || src == nullptr))
            {
                std::stringstream ss;
                ss << "Invalid state in copyInputBuffers: totalElements=" << totalElements
                   << " but dst=" << dst << " src=" << src << " for tensor "
                   << descriptor.getName();
                throw std::runtime_error(ss.str());
            }

            if(totalElements > 0)
            {
                HIP_CHECK_EXC(hipMemcpy(
                    dst, src, multiplyElementSize(totalElements, descriptor.elementBytes()), kind));
            }
            return dst;
        }

        std::ostream& operator<<(std::ostream& stream, PruneSparseMode const& mode)
        {
            std::string strValue;

            if(mode == PruneSparseMode::PruneRandom)
                strValue = "PruneRandom";
            else if(mode == PruneSparseMode::PruneXX00)
                strValue = "PruneXX00";
            else if(mode == PruneSparseMode::PruneX0X0)
                strValue = "PruneX0X0";
            else if(mode == PruneSparseMode::Prune0XX0)
                strValue = "Prune0XX0";
            else if(mode == PruneSparseMode::PruneX00X)
                strValue = "PruneX00X";
            else if(mode == PruneSparseMode::Prune0X0X)
                strValue = "Prune0X0X";
            else if(mode == PruneSparseMode::Prune00XX)
                strValue = "Prune00XX";
            else
                throw std::runtime_error(
                    concatenate("Invalid PruneSparseMode value: ", static_cast<int>(mode)));

            return stream << strValue;
        }

        std::istream& operator>>(std::istream& stream, PruneSparseMode& mode)
        {
            std::string strValue;
            stream >> strValue;

            if(strValue == "PruneRandom")
                mode = PruneSparseMode::PruneRandom;
            else if(strValue == "PruneXX00")
                mode = PruneSparseMode::PruneXX00;
            else if(strValue == "PruneX0X0")
                mode = PruneSparseMode::PruneX0X0;
            else if(strValue == "Prune0XX0")
                mode = PruneSparseMode::Prune0XX0;
            else if(strValue == "PruneX00X")
                mode = PruneSparseMode::PruneX00X;
            else if(strValue == "Prune0X0X")
                mode = PruneSparseMode::Prune0X0X;
            else if(strValue == "Prune00XX")
                mode = PruneSparseMode::Prune00XX;
            else if(std::all_of(strValue.begin(), strValue.end(), isdigit))
            {
                int value = atoi(strValue.c_str());
                if(value >= 0 && value < static_cast<int>(PruneSparseMode::MaxPruneMode))
                    mode = static_cast<PruneSparseMode>(value);
                else
                    throw std::runtime_error(
                        concatenate("Can't convert ", strValue, " to PruneSparseMode."));
            }
            else
            {
                throw std::runtime_error(
                    concatenate("Can't convert ", strValue, " to PruneSparseMode."));
            }

            return stream;
        }

        size_t getSwizzledTensorNumAllocatedElements(const TensorDescriptor& desc,
                                                     size_t                  miM_N,
                                                     size_t                  miK,
                                                     size_t                  packK)
        {
            // TODO: currently [0][1] = k, (m or n) is based on TN, need to make this generic in the future
            const auto k         = desc.sizes()[0];
            const auto m_n       = desc.sizes()[1];
            const auto b         = desc.sizes()[2];
            const auto swizzleK  = miK * packK;
            const auto paddedM_N = RoundUpToMultiple(m_n, miM_N);
            const auto paddedK   = RoundUpToMultiple(k, swizzleK);
            return paddedM_N * paddedK * b;
        }

        size_t getSwizzledMXTensorNumAllocatedElements(const TensorDescriptor& desc,
                                                       size_t                  dimk,
                                                       bool                    unrollMajor)
        {
            const auto k    = unrollMajor ? desc.sizes()[0] : desc.sizes()[1];
            const auto m_n  = unrollMajor ? desc.sizes()[1] : desc.sizes()[0];
            const auto b    = desc.sizes()[2];
            const auto padk = (k + dimk - 1) / dimk * dimk;
            return padk * m_n * b;
        }

        double DataInitialization::GetRepresentativeBetaValue(po::variables_map const& args)
        {
            auto argValue = args["init-beta"].as<int>();

            if(argValue == 0)
                return 0.0;

            if(argValue == 1)
                return 1.0;

            return 1.5;
        }

        // Padded bytes of each tensor that createRotatingInput copies for a problem. Slots follow
        // the constructor's layout, with A2A_BUF after METADATA, and each is padded like the copies.
        // Shared by the sizing in the constructor and by getRotatingSize so that the pool reserved
        // for a problem is exactly what its copies need.
        template <typename IsPresent>
        static std::vector<size_t> getRotatingTensorSizes(ContractionProblemGemm const& problem,
                                                          IsPresent const&              isPresent)
        {
            std::vector<size_t> sizes(ContractionProblemGemm::TENSOR::METADATA + 2, 0);
            for(int32_t t : {ContractionProblemGemm::TENSOR::A,
                             ContractionProblemGemm::TENSOR::B,
                             ContractionProblemGemm::TENSOR::C,
                             ContractionProblemGemm::TENSOR::D,
                             ContractionProblemGemm::TENSOR::E,
                             ContractionProblemGemm::TENSOR::SCALEA,
                             ContractionProblemGemm::TENSOR::SCALEB,
                             ContractionProblemGemm::TENSOR::BIAS,
                             ContractionProblemGemm::TENSOR::SCALEALPHAVEC,
                             ContractionProblemGemm::TENSOR::METADATA,
                             ContractionProblemGemm::TENSOR::A2A_BUF})
            {
                if(t == ContractionProblemGemm::TENSOR::C && !problem.beta())
                    continue;
                if(!isPresent(t))
                    continue;
                size_t const slot = t == ContractionProblemGemm::TENSOR::A2A_BUF
                                        ? ContractionProblemGemm::TENSOR::METADATA + 1
                                        : t;
                sizes[slot] = rotatingBytes(problem.tensors()[t].totalAllocatedBytes());
            }
            return sizes;
        }

        DataInitialization::DataInitialization(po::variables_map const&    args,
                                               ClientProblemFactory const& problemFactory)
            : m_maxBatch(0)
            , m_initializationSeed(args["init-seed"].as<unsigned int>())
            , m_stridedBatched(args["strided-batched"].as<bool>())
            , m_sparse(args["sparse"].as<int>())
            , m_cEqualsD(args["c-equal-d"].as<bool>() || args["sparse"].as<int>())
            , m_validateOutput(args["num-elements-to-validate"].as<int>() != 0
                               || (args.count("freivalds") && args["freivalds"].as<bool>()))
            , m_keepPristineCopyOnGPU(args["pristine-on-gpu"].as<bool>())
            , m_workspaceSize(problemFactory.workspaceSize())
            , m_pruneMode(args["prune-mode"].as<PruneSparseMode>())
            , m_mxScaleFormat(args["mx-scale-format"].as<int>())
            , m_mxDataGenerator(
                  args.count("mx-data-generator") ? args["mx-data-generator"].as<int>() : -1)

        {
            {
                hipDeviceProp_t prop;
                HIP_CHECK_EXC(hipGetDevice(&m_deviceId));
                HIP_CHECK_EXC(hipGetDeviceProperties(&prop, m_deviceId));
                m_mxScaleLayout
                    = hostnumerics::detail::mxScaleStorageLayoutForArchName(prop.gcnArchName);
            }

            m_rotatingBuffer
                = args["rotating-buffer-size"].as<int32_t>() * 1024 * 1024; // Change to bytes
            m_rotatingMode   = args["rotating-buffer-mode"].as<int32_t>();
            m_boundsCheck    = args["bounds-check"].as<BoundsCheckMode>();
            m_curBoundsCheck = m_boundsCheck;
            m_verifyUploadSkip
                = args.count("verify-upload-skip") && args["verify-upload-skip"].as<bool>();
            // Also settable from the environment so the pytest-driven client runs can enable it.
            if(char const* env = std::getenv("TENSILELITE_VERIFY_UPLOAD_SKIP"))
                m_verifyUploadSkip = m_verifyUploadSkip || std::string(env) == "1";

            if(m_boundsCheck == BoundsCheckMode::GuardPageAll)
            {
                //GuardPageAll needs 2 runs per solution.
                //First run perform front side guard page checking.
                m_curBoundsCheck     = BoundsCheckMode::GuardPageFront;
                m_numRunsPerSolution = 2;
            }

            std::vector<std::vector<double>> activationAdditionalArgs;
            if(args.count("activation-additional-args"))
                activationAdditionalArgs
                    = args["activation-additional-args"].as<std::vector<std::vector<double>>>();

            if(problemFactory.problems().empty())
            {
                throw std::runtime_error("No problems in ProblemFactory.");
            }

            // Add switch cases here if needed. ex. GEMM, GEMM+GEMM

            // Get tensor info from problem factory.
            // TODO: Let ContractionProblemGroupedGemm use the same API as ContractionProblemGemm if possible.
            {
                auto const& p = problemFactory.problems()[0];
                if(auto ptr = dynamic_cast<ContractionProblemGroupedGemm const*>(p.get()))
                {
                    const ContractionProblemGroupedGemm& grouped = (*ptr);
                    if(problemFactory.problems().size() != 1)
                    {
                        throw std::runtime_error("Currently only supports one ContractionProblem "
                                                 "if grouped gemm is found in the ProblemFactory.");
                    }
                    m_vdata.resize(grouped.gemms[0].tensors().size());
                    m_cdata.resize(grouped.gemms[0].constants().size());
                }
                else
                {
                    m_vdata.resize(problemFactory.problems()[0]->tensors().size());
                    m_cdata.resize(problemFactory.problems()[0]->constants().size());
                }
            }

            for(auto const& p : problemFactory.problems())
            {
                if(auto ptr = dynamic_cast<ContractionProblemGemm const*>(p.get()))
                {
                    const ContractionProblemGemm& problem = (*ptr);
                    for(size_t i = 0; i < problem.tensors().size(); i++)
                    {
                        auto dataType = problem.tensors()[i].dataType();
                        if(m_vdata[i].pristine.find(dataType) == m_vdata[i].pristine.end())
                        {
                            m_vdata[i].pristine[dataType]             = PristineUnit();
                            m_vdata[i].pristine[dataType].maxElements = 0;
                        }
                        auto& pristine = m_vdata[i].pristine[dataType];
                        pristine.initDescriptor.resize(1);

                        auto numAllocatedElements = problem.tensors()[i].totalAllocatedElements();
                        auto numAllocatedBytes    = problem.tensors()[i].totalAllocatedBytes();

                        if((problem.swizzleTensorA() && i == ContractionProblemGemm::TENSOR::A)
                           || (problem.swizzleTensorB() && i == ContractionProblemGemm::TENSOR::B))
                        {
                            //TODO: support more swizzle types,
                            //      currently, if A then it means MiM = 16, if B then it means MiN = 16
                            size_t MiM_N = 16, MiK = 0, MiKv = 0, PackK = 0;
                            detail::calculateKforSwizzling(dataType, MiK, MiKv, PackK);
                            numAllocatedElements = detail::getSwizzledTensorNumAllocatedElements(
                                problem.tensors()[i], MiM_N, MiK, PackK, /*padTo64Bytes=*/true);
                            numAllocatedBytes = multiplyElementSize(
                                numAllocatedElements, rocisa::GetElementSize(dataType));
                        }
                        if(i == ContractionProblemGemm::TENSOR::MXSA && problem.mxBlockA() != 0)
                        {
                            bool   unrollMajor   = (problem.freeIndicesA()[0].i != 0);
                            size_t MX            = problem.mxBlockA();
                            size_t dimk          = 128 / MX;
                            numAllocatedElements = getSwizzledMXTensorNumAllocatedElements(
                                problem.tensors()[i], dimk, unrollMajor);
                        }
                        else if(i == ContractionProblemGemm::TENSOR::MXSB
                                && problem.mxBlockB() != 0)
                        {
                            bool   unrollMajor   = (problem.freeIndicesB()[0].i != 0);
                            size_t MX            = problem.mxBlockB();
                            size_t dimk          = 128 / MX;
                            numAllocatedElements = getSwizzledMXTensorNumAllocatedElements(
                                problem.tensors()[i], dimk, unrollMajor);
                        }

                        pristine.maxElements = std::max(pristine.maxElements, numAllocatedElements);

                        if(m_vdata[i].name.empty())
                        {
                            m_vdata[i].name = problem.tensors()[i].getName();
                        }
                        else if(m_vdata[i].name != problem.tensors()[i].getName())
                        {
                            std::string s = "Input tensor name " + problem.tensors()[i].getName()
                                            + " not match the pristine name " + m_vdata[i].name
                                            + " at index " + std::to_string(i) + ".";
                            throw std::runtime_error(s.c_str());
                        }
                    }
                    auto constants = problem.constants();
                    for(size_t i = 0; i < constants.size(); i++)
                    {
                        if(m_cdata[i].name.empty())
                        {
                            m_cdata[i].name = constants[i].name;
                        }
                        else if(m_cdata[i].name != constants[i].name)
                        {
                            std::string s = "Input constant name " + constants[i].name
                                            + " not match the pristine name " + m_cdata[i].name
                                            + " at index " + std::to_string(i) + ".";
                            throw std::runtime_error(s.c_str());
                        }
                    }

                    size_t numOfBatch = 1;
                    for(size_t i = 0; i < problem.batchIndices().size(); i++)
                        numOfBatch *= problem.batchSize(i);
                    m_maxBatch = std::max(m_maxBatch, numOfBatch);
                }
                else if(auto ptr = dynamic_cast<ContractionProblemGroupedGemm const*>(p.get()))
                {
                    const ContractionProblemGroupedGemm& problems = (*ptr);

                    struct gElement
                    {
                        size_t              maxElements;
                        std::vector<size_t> offsets;
                    };
                    auto gElements
                        = std::vector<std::map<rocisa::DataType, gElement>>(m_vdata.size());
                    for(auto const& problem : problems.gemms)
                    {
                        for(size_t i = 0; i < problem.tensors().size(); i++)
                        {
                            auto dataType = problem.tensors()[i].dataType();
                            if(m_vdata[i].pristine.find(dataType) == m_vdata[i].pristine.end())
                            {
                                m_vdata[i].pristine[dataType]             = PristineUnit();
                                m_vdata[i].pristine[dataType].maxElements = 0;
                            }
                            if(gElements[i].find(dataType) == gElements[i].end())
                            {
                                gElements[i][dataType].maxElements = 0;
                            }
                            auto& pristine = m_vdata[i].pristine[dataType];
                            pristine.initDescriptor.resize(problems.gemms.size());
                            gElements[i][dataType].maxElements
                                += problem.tensors()[i].totalAllocatedElements();
                            gElements[i][dataType].offsets.push_back(
                                problem.tensors()[i].totalAllocatedElements());
                            if(m_vdata[i].name.empty())
                            {
                                m_vdata[i].name = problem.tensors()[i].getName();
                            }
                            else if(m_vdata[i].name != problem.tensors()[i].getName())
                            {
                                std::string s = "Input tensor name "
                                                + problem.tensors()[i].getName()
                                                + " not match the pristine name " + m_vdata[i].name
                                                + " at index " + std::to_string(i) + ".";
                                throw std::runtime_error(s.c_str());
                            }
                        }
                        auto constants = problem.constants();
                        for(size_t i = 0; i < constants.size(); i++)
                        {
                            if(m_cdata[i].name.empty())
                            {
                                m_cdata[i].name = constants[i].name;
                            }
                            else if(m_cdata[i].name != constants[i].name)
                            {
                                std::string s = "Input constant name " + constants[i].name
                                                + " not match the pristine name " + m_cdata[i].name
                                                + " at index " + std::to_string(i) + ".";
                                throw std::runtime_error(s.c_str());
                            }
                        }

                        size_t numOfBatch = 1;
                        for(size_t i = 0; i < problem.batchIndices().size(); i++)
                            numOfBatch *= problem.batchSize(i);
                        m_maxBatch = std::max(m_maxBatch, numOfBatch);
                    }

                    // Update maxElements
                    for(size_t i = 0; i < gElements.size(); i++)
                    {
                        for(auto it : gElements[i])
                        {
                            auto& pristine = m_vdata[i].pristine[it.first];
                            pristine.maxElements
                                = std::max(pristine.maxElements, it.second.maxElements);
                            if(pristine.groupedGemmOffsets.empty())
                            {
                                pristine.groupedGemmOffsets = it.second.offsets;
                            }
                            else
                            {
                                if(pristine.groupedGemmOffsets.size() != it.second.offsets.size())
                                {
                                    throw std::runtime_error(
                                        "Unable to update groupedGemmOffsets.");
                                }
                                for(size_t j = 0; j < it.second.offsets.size(); j++)
                                {
                                    pristine.groupedGemmOffsets[j] = std::max(
                                        pristine.groupedGemmOffsets[j], it.second.offsets[j]);
                                }
                            }
                        }
                    }
                }
            }

            // Init tensors
            for(size_t i = 0; i < m_vdata.size(); i++)
            {
                std::string initName = "init-" + m_vdata[i].name;
                std::string typeName = m_vdata[i].name + "-type";
                if(args.count(initName))
                {
                    m_vdata[i].init = args[initName].as<InitMode>();
                }
                else if(m_vdata[i].name == "Synchronizer")
                {
                    m_vdata[i].init = InitMode::Zero;
                }
                else
                {
                    m_vdata[i].init = InitMode::Zero;
                }

                for(auto p = m_vdata[i].pristine.begin(); p != m_vdata[i].pristine.end();)
                {
                    // Remove pristine with maxElements = 0
                    if(p->second.maxElements == 0)
                    {
                        p = m_vdata[i].pristine.erase(p);
                        continue;
                    }

                    if(m_curBoundsCheck == BoundsCheckMode::NaN)
                    {
                        p->second.maxElements += 1024;
                    }
                    else if(m_curBoundsCheck == BoundsCheckMode::GuardPageFront
                            || m_curBoundsCheck == BoundsCheckMode::GuardPageBack)
                    {
                        float  dataTypeSize = DataTypeInfo::Get(p->first).elementSize;
                        size_t roundUpSize  = divideElementSize(pageSize, dataTypeSize);
                        p->second.maxElements
                            = RoundUpToMultiple<size_t>(p->second.maxElements, roundUpSize);
                        // No bias page guard
                    }
                    ++p;
                }
                std::cout << "Tensor name " << m_vdata[i].name << " init mode "
                          << ToString(m_vdata[i].init) << std::endl;
            }

            // The first rotating slot holds the pristine inputs, so it must match the post-bounds-check
            // pristine.maxElements (e.g. guard page round-up). The rotating copies are instead sized
            // per problem, as prepareRotatingGPUOutput copies only the problem's own tensors.
            if(m_rotatingBuffer)
            {
                m_rm.reset();
                bool isRMInitPost = false;
                // A tensor with a pristine buffer is the one that has a non-null input pointer.
                std::function<std::vector<size_t>(ContractionProblemGemm const&)> getCopySizes
                    = [&](ContractionProblemGemm const& problem) {
                    return getRotatingTensorSizes(problem, [&](int32_t t) {
                        auto it = m_vdata[t].pristine.find(problem.tensors()[t].dataType());
                        return it != m_vdata[t].pristine.end() && it->second.maxElements != 0;
                    });
                };
                for(auto const& p : problemFactory.problems())
                {
                    if(auto ptr = dynamic_cast<ContractionProblemGemm const*>(p.get()))
                    {
                        std::vector<size_t>           vec_rm;
                        const ContractionProblemGemm& problem = *ptr;
                        for(size_t i = 0; i < problem.tensors().size(); i++)
                        {
                            if(i > ContractionProblemGemm::TENSOR::METADATA
                               && i != ContractionProblemGemm::TENSOR::A2A_BUF)
                                continue;
                            auto dataType = problem.tensors()[i].dataType();
                            auto it       = m_vdata[i].pristine.find(dataType);
                            if(i == ContractionProblemGemm::TENSOR::C && problem.beta() == 0.0)
                            {
                                vec_rm.push_back(0);
                                continue;
                            }
                            if(it == m_vdata[i].pristine.end() || it->second.maxElements == 0)
                            {
                                vec_rm.push_back(0);
                                continue;
                            }
                            size_t const bytes = multiplyElementSize(
                                it->second.maxElements, DataTypeInfo::Get(dataType).elementSize);
                            vec_rm.push_back(rotatingBytes(bytes));
                        }
                        if(!isRMInitPost)
                        {
                            m_rm         = std::make_shared<RotatingMemory>(vec_rm.size());
                            isRMInitPost = true;
                        }
                        m_rm->addRotatingSize(getCopySizes(problem));
                        m_rm->raiseOriginalSizes(vec_rm);
                    }
                    else if(auto ptr = dynamic_cast<ContractionProblemGroupedGemm const*>(p.get()))
                    {
                        const ContractionProblemGroupedGemm& grouped = *ptr;
                        std::vector<size_t>                  vec_rm;
                        for(auto const& problem : grouped.gemms)
                        {
                            std::vector<size_t> tmp_rm;
                            for(size_t i = 0; i < problem.tensors().size(); i++)
                            {
                                if(i > ContractionProblemGemm::TENSOR::METADATA
                                   && i != ContractionProblemGemm::TENSOR::A2A_BUF)
                                    continue;
                                auto dataType = problem.tensors()[i].dataType();
                                auto it       = m_vdata[i].pristine.find(dataType);
                                if(i == ContractionProblemGemm::TENSOR::C && problem.beta() == 0.0)
                                {
                                    tmp_rm.push_back(0);
                                    continue;
                                }
                                if(it == m_vdata[i].pristine.end() || it->second.maxElements == 0)
                                {
                                    tmp_rm.push_back(0);
                                    continue;
                                }
                                size_t const bytes
                                    = multiplyElementSize(it->second.maxElements,
                                                          DataTypeInfo::Get(dataType).elementSize);
                                tmp_rm.push_back(rotatingBytes(bytes));
                            }
                            if(vec_rm.empty())
                            {
                                vec_rm = std::move(tmp_rm);
                            }
                            else
                            {
                                if(vec_rm.size() != tmp_rm.size())
                                {
                                    throw std::runtime_error("Unable to update vec_rm.");
                                }
                                for(size_t j = 0; j < tmp_rm.size(); j++)
                                {
                                    vec_rm[j] += tmp_rm[j];
                                }
                            }
                        }
                        if(!isRMInitPost)
                        {
                            m_rm         = std::make_shared<RotatingMemory>(vec_rm.size());
                            isRMInitPost = true;
                        }
                        m_rm->addRotatingSize(vec_rm);
                    }
                }
            }

            // Init contants
            for(size_t i = 0; i < m_cdata.size(); i++)
            {
                std::string initName = "init-" + m_cdata[i].name;
                m_cdata[i].dataType  = rocisa::DataType::None;
                // FIXME: Currently hardcoded
                if(m_cdata[i].name.find("activation") != std::string::npos)
                {
                    double value = 0.0;
                    if(activationAdditionalArgs.empty())
                    {
                        value = hostnumericsUniformDouble(
                            -2.0,
                            2.0,
                            DataInitializationKey{m_initializationSeed,
                                                  stableDataInitializationStream(
                                                      m_cdata[i].name + ".activation-argument")});
                    }
                    else
                    {
                        std::string            name   = m_cdata[i].name;
                        std::string            prefix = "activation-";
                        std::string::size_type pos    = name.find(prefix);

                        size_t index = -1;
                        if(pos != std::string::npos)
                        {
                            name.erase(pos, prefix.length());
                            index = greekToIndex(name);
                        }
                        // FIXME: Valgrind error: Invalid read of size 8
                        const auto& actArgs = activationAdditionalArgs[0];
                        value = (index >= actArgs.size()) ? actArgs[actArgs.size() - 1]
                                                          : actArgs[index];
                    }
                    m_cdata[i].freeValue = value;
                    m_cdata[i].init      = InitMode::Free;
                }
                else if(args.count(initName))
                {
                    m_cdata[i].init = args[initName].as<InitMode>();
                }
                else
                {
                    m_cdata[i].init = InitMode::Zero;
                }
                std::cout << "constant name " << m_cdata[i].name << " init mode "
                          << ToString(m_cdata[i].init) << std::endl;
            }

            if(m_mxDataGenerator == 1)
                std::cout << "Coordinated MX generation: on for MX and "
                             "non-MX FP8/BF8 inputs"
                          << std::endl;
            else if(m_mxDataGenerator == 0)
                std::cout << "MX data generator: off, A/B use init-a/init-b as non-MX inputs, "
                             "MX scales use init-mx-a/init-mx-b"
                          << std::endl;

            // Need refactor, gemm a, b, c, d only
            m_problemDependentData = 0;
            for(size_t i = 0; i < 4; i++)
            {
                m_problemDependentData
                    = m_problemDependentData || IsProblemDependent(m_vdata[i].init);
            }
            m_problemDependentData
                |= (m_sparse
                    | (args["bias-type-args"].as<std::vector<rocisa::DataType>>().size() > 1));

            // Force problem-dependent initialization for coordinated MX FP4 generation.
            if(args.count("mx-a-block") && args["mx-a-block"].as<int>() > 0)
                m_problemDependentData = true;
            if(args.count("mx-b-block") && args["mx-b-block"].as<int>() > 0)
                m_problemDependentData = true;
            if(m_mxDataGenerator == 1)
                m_problemDependentData = true;

            allocNewCPUInputs();
            allocNewGPUInputs();

            for(size_t i = 0; i < m_vdata.size(); ++i)
            {
                auto& it = m_vdata[i];
                for(auto& p : it.pristine)
                {
                    auto  dataTypeSize = DataTypeInfo::Get(p.first).elementSize;
                    auto& pUnit        = p.second;
                    // Init and copy valid from cpu to gpu, only copies when != dependent data
                    if(!m_problemDependentData)
                    {
                        initArray(p.first,
                                  it.init,
                                  pUnit.cpuInput.valid.get(),
                                  pUnit.maxElements,
                                  DataInitializationKey{m_initializationSeed,
                                                        stableDataInitializationStream(it.name)});
                        HIP_CHECK_EXC(
                            hipMemcpy(pUnit.gpuInput.valid.get(),
                                      pUnit.cpuInput.valid.get(),
                                      multiplyElementSize(pUnit.maxElements, dataTypeSize),
                                      hipMemcpyHostToDevice));
                        pUnit.swizzlePadsTo64Bytes.reset();
                        pUnit.gpuValidEpoch    = m_inputEpoch;
                        pUnit.gpuValidElements = pUnit.maxElements;
                    }
                    // Init and copy bad from cpu to gpu
                    if(pUnit.gpuInput.bad && pUnit.cpuInput.bad)
                    {
                        const auto bytes = multiplyElementSize(pUnit.maxElements, dataTypeSize);
                        const bool finiteOnly = p.first == rocisa::DataType::Float4
                                                || p.first == rocisa::DataType::Float6
                                                || p.first == rocisa::DataType::BFloat6;
                        if((i == ContractionProblemGemm::TENSOR::A
                            || i == ContractionProblemGemm::TENSOR::B)
                           && finiteOnly)
                        {
                            // Packed FP4 and FP6 operands have no NaN or infinity. All ones
                            // fills every input lane with its most negative finite value.
                            std::memset(pUnit.cpuInput.bad.get(), 0xff, bytes);
                        }
                        else
                        {
                            initArray(p.first,
                                      InitMode::BadOutput,
                                      pUnit.cpuInput.bad.get(),
                                      pUnit.maxElements,
                                      DataInitializationKey{
                                          m_initializationSeed,
                                          stableDataInitializationStream(it.name + ".bad-output")});
                        }
                        HIP_CHECK_EXC(hipMemcpy(pUnit.gpuInput.bad.get(),
                                                pUnit.cpuInput.bad.get(),
                                                bytes,
                                                hipMemcpyHostToDevice));
                    }
                }
            }
        }

        void DataInitialization::allocNewCPUInputs()
        {
            for(auto& it : m_vdata)
            {
                for(auto& p : it.pristine)
                {
                    auto&  pUnit = p.second;
                    size_t size  = multiplyElementSize(pUnit.maxElements,
                                                      DataTypeInfo::Get(p.first).elementSize);
                    if(size <= 0)
                    {
                        throw std::runtime_error("Size not exists.");
                    }

                    std::stringstream ss;
                    ss << "Failed to allocate cpu input " << it.name << " type("
                       << DataTypeInfo::Get(p.first).abbrev
                       << "), element size: " << DataTypeInfo::Get(p.first).elementSize
                       << ", element length: " << pUnit.maxElements;

                    if(!pUnit.cpuInput.current)
                    {
                        auto ptr
                            = std::shared_ptr<void>(std::malloc(size), [](auto p) { free(p); });
                        if(ptr == nullptr)
                        {
                            std::stringstream s;
                            s << "[input]" << ss.str();
                            throw std::runtime_error(s.str().c_str());
                        }
                        pUnit.cpuInput.current = ptr;
                    }
                    if(!pUnit.cpuInput.valid)
                    {
                        auto ptr
                            = std::shared_ptr<void>(std::malloc(size), [](auto p) { free(p); });
                        if(ptr == nullptr)
                        {
                            std::stringstream s;
                            s << "[valid]" << ss.str();
                            throw std::runtime_error(s.str().c_str());
                        }
                        pUnit.cpuInput.valid = ptr;
                    }
                    if(!pUnit.cpuInput.bad && m_curBoundsCheck == BoundsCheckMode::NaN)
                    {
                        auto ptr
                            = std::shared_ptr<void>(std::malloc(size), [](auto p) { free(p); });
                        if(ptr == nullptr)
                        {
                            std::stringstream s;
                            s << "[bad]" << ss.str();
                            throw std::runtime_error(s.str().c_str());
                        }
                        pUnit.cpuInput.bad = ptr;
                    }
                }
            }
            return;
        }

        void DataInitialization::allocNewGPUInputs()
        {
            void* guardPagePtr;
            bool  enableGuardPage = (m_curBoundsCheck == BoundsCheckMode::GuardPageFront
                                    || m_curBoundsCheck == BoundsCheckMode::GuardPageBack);
            std::shared_ptr<void> tmpPtr;
            if(m_rotatingBuffer > 0)
            {
                m_rm->createRotatingMemory(m_rotatingMode, m_rotatingBuffer);
            }

            size_t   offset    = 0;
            uint32_t tensorIdx = 0;
            for(auto& it : m_vdata)
            {
                for(auto& p : it.pristine)
                {
                    auto&  pUnit = p.second;
                    size_t size  = multiplyElementSize(pUnit.maxElements,
                                                      DataTypeInfo::Get(p.first).elementSize);

                    std::stringstream ss;
                    ss << "[" << tensorIdx << "]"
                       << "Failed to allocate gpu input " << it.name << " type("
                       << DataTypeInfo::Get(p.first).abbrev
                       << "), element size: " << DataTypeInfo::Get(p.first).elementSize
                       << ", element length: " << pUnit.maxElements;

                    if(!pUnit.gpuInput.current)
                    {
                        if(enableGuardPage)
                        {
                            HIP_CHECK_EXC(hipMalloc(&guardPagePtr, pageSize));
                            m_guardPages.push_back(std::shared_ptr<void>(guardPagePtr, hipFree));
                        }
                        std::shared_ptr<void> ptr;
                        if(m_rotatingBuffer)
                        {
                            auto const& mem = m_rm->getRotatingMemory();
                            if(tensorIdx <= ContractionProblemGemm::TENSOR::METADATA)
                                ptr = mem[0][tensorIdx].data;
                            else
                                ptr = allocNewGPUBuffer<void>(it.name.c_str(), size);
                        }
                        else
                        {
                            ptr = allocNewGPUBuffer<void>(it.name.c_str(), size);
                        }
                        if(ptr == nullptr)
                        {
                            std::stringstream s;
                            s << "[input gpu]" << ss.str();
                            throw std::runtime_error(s.str().c_str());
                        }
                        pUnit.gpuInput.current = ptr;
                        std::string n          = "batch" + it.name;
                        auto        batch_ptr
                            = allocNewGPUBuffer<void*>(n.c_str(), sizeof(uint8_t*) * m_maxBatch);
                        if(batch_ptr == nullptr)
                            throw std::runtime_error("out of batch gpu memory");
                        pUnit.gpuInput.batch = batch_ptr;
                    }
                    if(!pUnit.gpuInput.valid)
                    {
                        if(enableGuardPage)
                        {
                            HIP_CHECK_EXC(hipMalloc(&guardPagePtr, pageSize));
                            m_guardPages.push_back(std::shared_ptr<void>(guardPagePtr, hipFree));
                        }
                        auto ptr = allocNewGPUBuffer<void>(it.name.c_str(), size);
                        if(ptr == nullptr)
                        {
                            std::stringstream s;
                            s << "[valid]" << ss.str();
                            throw std::runtime_error(s.str().c_str());
                        }
                        pUnit.gpuInput.valid = ptr;
                    }
                    if(!pUnit.gpuInput.bad)
                    {
                        if(enableGuardPage)
                        {
                            HIP_CHECK_EXC(hipMalloc(&guardPagePtr, pageSize));
                            m_guardPages.push_back(std::shared_ptr<void>(guardPagePtr, hipFree));
                        }
                        auto ptr = allocNewGPUBuffer<void>(it.name.c_str(), size);
                        if(ptr == nullptr)
                        {
                            std::stringstream s;
                            s << "[bad]" << ss.str();
                            throw std::runtime_error(s.str().c_str());
                        }
                        pUnit.gpuInput.bad = ptr;
                    }
                }
                tensorIdx++;
            }

            if(!m_workspacePristine)
            {
                std::shared_ptr<void> ptr = nullptr;
                if(m_workspaceSize > 0)
                {
                    ptr = allocNewGPUBuffer<void>("ws", m_workspaceSize);
                    if(ptr == nullptr)
                        throw std::runtime_error(
                            "out of gpu memory while allocating workspace size");
                }
                m_workspacePristine = ptr;
            }
        }

        void DataInitialization::initializeGPUBatchedInputs(ContractionProblemGemm const& problem)
        {
            auto batchIdxs = problem.batchIndices();
            // FIXME: batch not supported for bias
            for(size_t i = 0; i < 4 /*m_vdata.size()*/; i++)
            {
                auto it = m_vdata[i].pristine.find(problem.tensors()[i].dataType());
                if(it == m_vdata[i].pristine.end())
                    continue;
                auto&               pUnit = m_vdata[i].pristine[problem.tensors()[i].dataType()];
                std::vector<size_t> batchIdx(batchIdxs.size(), 0);
                ptrdiff_t           padding = 0;
                for(size_t j = 0; j < batchIdxs.size(); j++)
                {
                    switch(i)
                    {
                    case 0:
                        batchIdx[j] = batchIdxs[j].a;
                        break;
                    case 1:
                        batchIdx[j] = batchIdxs[j].b;
                        break;
                    case 2:
                        batchIdx[j] = batchIdxs[j].c;
                        break;
                    case 3:
                        batchIdx[j] = batchIdxs[j].d;
                        break;
                    }
                }
                if(m_curBoundsCheck == BoundsCheckMode::NaN)
                {
                    padding
                        = (pUnit.maxElements - problem.tensors()[i].totalAllocatedElements()) / 2;
                }
                else if(m_curBoundsCheck == BoundsCheckMode::GuardPageBack)
                {
                    padding = pUnit.maxElements - problem.tensors()[i].totalAllocatedElements();

                    if((problem.swizzleTensorA() && i == ContractionProblemGemm::TENSOR::A)
                       || (problem.swizzleTensorB() && i == ContractionProblemGemm::TENSOR::B))
                    {
                        //TODO: support more swizzle types,
                        //      currently, if A then it means MiM = 16, if B then it means MiN = 16
                        size_t MiM_N = 16, MiK = 0, MiKv = 0, PackK = 0;
                        detail::calculateKforSwizzling(problem.tensors()[i].dataType(), MiK, MiKv, PackK);
                        padding = pUnit.maxElements
                                  - detail::getSwizzledTensorNumAllocatedElements(
                                      problem.tensors()[i], MiM_N, MiK, PackK, /*padTo64Bytes=*/true);
                    }
                }
                padding = multiplyElementSize(
                    padding, DataTypeInfo::Get(problem.tensors()[i].dataType()).elementSize);
                uint8_t* offset = (uint8_t*)pUnit.gpuInput.current.get();
                uploadBatchedPointers(pUnit, offset + padding, problem.tensors()[i], batchIdx);

                if(problem.useBias() && problem.biasSrc() == i)
                {
                    auto& pUnitBias = m_vdata[ContractionProblemGemm::TENSOR::BIAS]
                                          .pristine[problem.bias().dataType()];
                    if(m_curBoundsCheck == BoundsCheckMode::NaN)
                    {
                        padding = (pUnitBias.maxElements
                                   - problem.tensors()[ContractionProblemGemm::TENSOR::BIAS]
                                         .totalAllocatedElements())
                                  / 2;
                    }
                    else if(m_curBoundsCheck == BoundsCheckMode::GuardPageBack)
                    {
                        padding = pUnitBias.maxElements
                                  - problem.tensors()[ContractionProblemGemm::TENSOR::BIAS]
                                        .totalAllocatedElements();
                    }
                    padding = multiplyElementSize(
                        padding,
                        DataTypeInfo::Get(
                            problem.tensors()[ContractionProblemGemm::TENSOR::BIAS].dataType())
                            .elementSize);
                    uint8_t* offset = (uint8_t*)pUnitBias.gpuInput.current.get();
                    uploadBatchedPointers(pUnitBias,
                                          offset + padding,
                                          problem.tensors()[ContractionProblemGemm::TENSOR::BIAS],
                                          batchIdx);
                }

                if((problem.sparse() == 1 && i == ContractionProblemGemm::TENSOR::A)
                   || (problem.sparse() == 2 && i == ContractionProblemGemm::TENSOR::B))
                {
                    auto caculate_padding = [](BoundsCheckMode mode, auto& p, auto& t) {
                        ptrdiff_t padding = 0;
                        if(mode == BoundsCheckMode::NaN)
                        {
                            padding = (p.maxElements - t.totalAllocatedElements()) / 2;
                        }
                        else if(mode == BoundsCheckMode::GuardPageBack)
                        {
                            padding = p.maxElements - t.totalAllocatedElements();
                        }
                        padding = multiplyElementSize(padding,
                                                      DataTypeInfo::Get(t.dataType()).elementSize);
                        return padding;
                    };

                    auto& pUnitM = m_vdata[ContractionProblemGemm::TENSOR::METADATA]
                                       .pristine[problem.metadata().dataType()];

                    padding = caculate_padding(
                        m_curBoundsCheck,
                        pUnitM,
                        problem.tensors()[ContractionProblemGemm::TENSOR::METADATA]);
                    offset = (uint8_t*)pUnitM.gpuInput.current.get();
                    uploadBatchedPointers(
                        pUnitM,
                        offset + padding,
                        problem.tensors()[ContractionProblemGemm::TENSOR::METADATA],
                        batchIdx);

                    auto& pUnitCp = m_vdata[ContractionProblemGemm::TENSOR::COMPRESSED]
                                        .pristine[problem.compressed().dataType()];
                    padding = caculate_padding(
                        m_curBoundsCheck,
                        pUnitCp,
                        problem.tensors()[ContractionProblemGemm::TENSOR::COMPRESSED]);
                    offset = (uint8_t*)pUnitCp.gpuInput.current.get();
                    uploadBatchedPointers(
                        pUnitCp,
                        offset + padding,
                        problem.tensors()[ContractionProblemGemm::TENSOR::COMPRESSED],
                        batchIdx);
                }
            }
        }

        void DataInitialization::uploadBatchedPointers(PristineUnit&              p,
                                                       uint8_t*                   base,
                                                       TensorDescriptor const&    tensor,
                                                       std::vector<size_t> const& batchIdx)
        {
            BatchedPointersKey key;
            key.base = base;
            for(auto& idx : batchIdx)
            {
                key.batchSizes.push_back(tensor.sizes().at(idx));
                key.batchStrides.push_back(tensor.strides().at(idx));
            }
            key.elementBytes
                = static_cast<size_t>(std::ceil(std::max(1.0f, tensor.elementBytes())));

            if(p.gpuBatchKey == key)
            {
                if(m_verifyUploadSkip)
                {
                    auto const            expected = batchedPointers(key);
                    std::vector<uint8_t*> onGPU(expected.size());
                    HIP_CHECK_EXC(hipMemcpy(onGPU.data(),
                                            p.gpuInput.batch.get(),
                                            onGPU.size() * sizeof(uint8_t*),
                                            hipMemcpyDeviceToHost));
                    if(onGPU != expected)
                        throw std::runtime_error(
                            "Stale GPU batched pointers of " + tensor.getName()
                            + ": DataInitialization skipped their upload because they were built "
                              "from the same start pointer and batch sizes and strides, but they "
                              "differ from the pointers that would be uploaded. Another writer "
                              "of gpuInput.batch does not reset gpuBatchKey, or a kernel wrote "
                              "into this buffer.");
                    ++m_verifiedBatchedPointerSkips;
                }
                return;
            }

            auto const pointers = batchedPointers(key);
            // Unknown until the copy has completed.
            p.gpuBatchKey.reset();
            HIP_CHECK_EXC(hipMemcpy(p.gpuInput.batch.get(),
                                    pointers.data(),
                                    pointers.size() * sizeof(uint8_t*),
                                    hipMemcpyHostToDevice));
            p.gpuBatchKey = std::move(key);
        }

        void DataInitialization::initializeCPUInputs(ContractionProblemGroupedGemm const& problem)
        {
            if(m_mxDataGenerator == 1)
                throw std::runtime_error("mx-data-generator=1 is not supported for grouped GEMM");
            if(std::any_of(m_vdata.begin(), m_vdata.end(), [](auto const& data) {
                   return hostnumerics::detail::isMaf(data.init);
               }))
                throw std::runtime_error("MAF initialization is not supported for grouped GEMM.");

            // May rewrite the host inputs the reference reads; over-reporting is safe.
            ++m_inputEpoch;
            for(size_t i = 0; i < m_vdata.size(); i++)
            {
                if(m_problemDependentData)
                {
                    if(i == ContractionProblemGemm::TENSOR::COMPRESSED
                       or i == ContractionProblemGemm::TENSOR::METADATA)
                        continue;
                    // Should this m_cEqualsD set in ContractionProblem or boost args?
                    for(auto& p : m_vdata[i].pristine)
                    {
                        uint64_t gemmInitOffset = 0;
                        for(size_t j = 0; j < problem.gemms.size(); j++)
                        {
                            auto& tensors = problem.gemms[j].tensors();
                            if(p.second.initDescriptor[j] != tensors[i])
                            {
                                p.second.initDescriptor[j] = tensors[i];
                                initArray(p.first,
                                          m_vdata[i].init,
                                          (void*)((int8_t*)p.second.cpuInput.valid.get()
                                                  + gemmInitOffset),
                                          tensors[i],
                                          DataInitializationKey{
                                              m_initializationSeed,
                                              stableDataInitializationStream(m_vdata[i].name) + j});
                                // FIXME: Should we init unused part to 0?
                                if((problem.gemms[j].sparse() == 1
                                    && i == ContractionProblemGemm::TENSOR::A)
                                   || (problem.gemms[j].sparse() == 2
                                       && i == ContractionProblemGemm::TENSOR::B))
                                {
                                    const TensorDescriptor& t = problem.gemms[j].sparse() == 2
                                                                    ? problem.gemms[j].b()
                                                                    : problem.gemms[j].a();
                                    int                     tDim;
                                    rocisa::DataType        tDataType;
                                    if(problem.gemms[j].sparse() == 2)
                                    {
                                        tDim      = problem.gemms[j].boundIndices()[0].b;
                                        tDataType = problem.gemms[j].b().dataType();
                                    }
                                    else
                                    {
                                        tDim      = problem.gemms[j].boundIndices()[0].a;
                                        tDataType = problem.gemms[j].a().dataType();
                                    }

                                    const TensorDescriptor& tM = problem.gemms[j].metadata();
                                    const TensorDescriptor& tC = problem.gemms[j].compressed();
                                    auto& pUnitM = m_vdata[ContractionProblemGemm::TENSOR::METADATA]
                                                       .pristine[p.first];
                                    auto& pUnitCp
                                        = m_vdata[ContractionProblemGemm::TENSOR::COMPRESSED]
                                              .pristine[p.first];
                                    pUnitM.initDescriptor[j]
                                        = tensors[ContractionProblemGemm::TENSOR::METADATA];
                                    pUnitCp.initDescriptor[j]
                                        = tensors[ContractionProblemGemm::TENSOR::COMPRESSED];
                                    initCPUSparseInput(
                                        m_pruneMode,
                                        (char*)p.second.cpuInput.valid.get() + gemmInitOffset,
                                        (char*)pUnitCp.cpuInput.valid.get() + gemmInitOffset,
                                        (char*)pUnitM.cpuInput.valid.get() + gemmInitOffset,
                                        t,
                                        tC,
                                        tM,
                                        tDim,
                                        problem.gemms[j].metadataLayout());
                                }
                            }
                            gemmInitOffset += multiplyElementSize(p.second.groupedGemmOffsets[j],
                                                                  tensors[i].elementBytes());
                        }
                    }
                }
            }
        }

        void DataInitialization::initializeCPUInputs(ContractionProblemGemm const& problem)
        {
            // May rewrite the host inputs the reference reads; over-reporting is safe.
            ++m_inputEpoch;
            // Always drive coordinated MX generation so data and scales stay
            // coordinated. initializeMXData also produces the arch-appropriate
            // swizzled scale into gpuInput.valid (when m_mxScaleLayout selects
            // one), so copySwizzledToGPUBuffer just forwards it; otherwise the
            // canonical scale (cpuInput.valid) is uploaded via the normal path.
            bool useMXGenerator = isMXProblem(problem);
            if(useMXGenerator)
                initializeMXData(problem);

            bool const generateNonMXAB = !useMXGenerator && m_mxDataGenerator == 1;
            if(generateNonMXAB)
            {
                if(problem.sparse())
                    throw std::runtime_error(
                        "mx-data-generator=1 does not support sparse problems");
                initNonMXSideWithMXGenerator(ContractionProblemGemm::TENSOR::A,
                                             ContractionProblemGemm::TENSOR::MXSA,
                                             problem.a(),
                                             problem.transA(),
                                             /*isMatrixA=*/true);
                initNonMXSideWithMXGenerator(ContractionProblemGemm::TENSOR::B,
                                             ContractionProblemGemm::TENSOR::MXSB,
                                             problem.b(),
                                             problem.transB(),
                                             /*isMatrixA=*/false);
            }

            auto& tensors = problem.tensors();
            for(size_t i = 0; i < m_vdata.size(); i++)
            {
                if(i == ContractionProblemGemm::TENSOR::COMPRESSED
                   or i == ContractionProblemGemm::TENSOR::METADATA)
                    continue;

                if(useMXGenerator
                   && (i == ContractionProblemGemm::TENSOR::A
                       || i == ContractionProblemGemm::TENSOR::B
                       || i == ContractionProblemGemm::TENSOR::MXSA
                       || i == ContractionProblemGemm::TENSOR::MXSB))
                    continue;

                if(generateNonMXAB
                   && (i == ContractionProblemGemm::TENSOR::A
                       || i == ContractionProblemGemm::TENSOR::B))
                    continue;

                if(m_problemDependentData)
                {
                    // Should this m_cEqualsD set in ContractionProblem or boost args?
                    for(auto& p : m_vdata[i].pristine)
                    {
                        // Only update when the descriptor changed
                        if(p.second.initDescriptor[0] != tensors[i])
                        {
                            p.second.initDescriptor[0] = tensors[i];
                            initArray(p.first,
                                      m_vdata[i].init,
                                      p.second.cpuInput.valid.get(),
                                      tensors[i],
                                      DataInitializationKey{
                                          m_initializationSeed,
                                          stableDataInitializationStream(m_vdata[i].name)});
                            if((problem.sparse() == 1 && i == ContractionProblemGemm::TENSOR::A)
                               || (problem.sparse() == 2 && i == ContractionProblemGemm::TENSOR::B))
                            {
                                const TensorDescriptor& t
                                    = problem.sparse() == 2 ? problem.b() : problem.a();
                                int              tDim;
                                rocisa::DataType tDataType;
                                if(problem.sparse() == 2)
                                {
                                    tDim      = problem.boundIndices()[0].b;
                                    tDataType = problem.b().dataType();
                                }
                                else
                                {
                                    tDim      = problem.boundIndices()[0].a;
                                    tDataType = problem.a().dataType();
                                }

                                const TensorDescriptor& tM = problem.metadata();
                                const TensorDescriptor& tC = problem.compressed();
                                auto& pUnitM = m_vdata[ContractionProblemGemm::TENSOR::METADATA]
                                                   .pristine[problem.metadata().dataType()];
                                auto& pUnitCp = m_vdata[ContractionProblemGemm::TENSOR::COMPRESSED]
                                                    .pristine[p.first];
                                pUnitM.initDescriptor[0]
                                    = tensors[ContractionProblemGemm::TENSOR::METADATA];
                                pUnitCp.initDescriptor[0]
                                    = tensors[ContractionProblemGemm::TENSOR::COMPRESSED];

                                initCPUSparseInput(m_pruneMode,
                                                   p.second.cpuInput.valid.get(),
                                                   pUnitCp.cpuInput.valid.get(),
                                                   pUnitM.cpuInput.valid.get(),
                                                   t,
                                                   tC,
                                                   tM,
                                                   tDim,
                                                   problem.metadataLayout());
                            }
                        }
                    }
                }
            }
        }

        using hipblaslt::hostnumerics::MxScaleStorageLayout;

        static bool isConstantScaleInitMode(InitMode mode)
        {
            switch(mode)
            {
            case InitMode::Zero:
            case InitMode::One:
            case InitMode::Two:
            case InitMode::Max:
            case InitMode::Inf:
            case InitMode::BadOutput:
                return true;
            default:
                return false;
            }
        }

        static bool canDecoupleMXScaleInit(InitMode dataInit, InitMode scaleInit)
        {
            if(dataInit == scaleInit)
                return true;
            return isConstantScaleInitMode(scaleInit);
        }

        void DataInitialization::initializeMXData(ContractionProblemGemm const& problem)
        {
            // Seeds A, B, MXSA, MXSB so the default-init loop in initializeCPUInputs
            // can skip them. MX sides use coordinated generation (data + scales
            // generated together); non-MX sides (mixed-mode A=MX, B=BF16) fall back
            // to the default initArray path so buffers don't stay uninitialised.
            auto const& tensors         = problem.tensors();
            bool const  abFromInitArray = (m_mxDataGenerator == 0);

            auto initTensorFromDefault = [&](int i) {
                for(auto& p : m_vdata[i].pristine)
                {
                    if(p.second.initDescriptor[0] != tensors[i])
                    {
                        p.second.initDescriptor[0] = tensors[i];
                        initArray(
                            p.first,
                            m_vdata[i].init,
                            p.second.cpuInput.valid.get(),
                            tensors[i],
                            DataInitializationKey{m_initializationSeed,
                                                  stableDataInitializationStream(m_vdata[i].name)});
                        ++m_inputEpoch;
                    }
                }
            };

            // Reset preswizzle flags; they will be set below if gpuInput.valid is populated.
            m_mxPreswizzledA = false;
            m_mxPreswizzledB = false;

            MxScaleStorageLayout layoutA = MxScaleStorageLayout::Natural;
            MxScaleStorageLayout layoutB = MxScaleStorageLayout::Natural;

            if(m_mxScaleFormat > 0 && m_mxScaleLayout == MxScaleStorageLayout::Tile32x8
               && m_currentSolution != nullptr)
            {
                auto const&      mi            = m_currentSolution->sizeMapping.matrixInstruction;
                size_t           MiK           = static_cast<size_t>(mi[2]);
                constexpr size_t swizzleTileMN = 32; // 2 SIMDs * 16 lanes per wave for MN access
                constexpr size_t tileK         = 256 / swizzleTileMN; // scale blocks per wave in K

                // The scale tensor is [K blocks, MN] for a K-contiguous operand and
                // the transpose of that for a free-dim contiguous one.
                auto scaleDimsFor = [](TensorDescriptor const& scaleDesc, size_t boundIdx) {
                    auto const& s = scaleDesc.sizes();
                    // returns {K blocks, MN}
                    return std::make_pair(s[boundIdx], s[boundIdx == 0 ? 1 : 0]);
                };

                if(MiK > 0)
                {
                    if(problem.mxBlockA() > 0 && MiK % problem.mxBlockA() == 0)
                    {
                        auto const [kBlocksA, mnA]
                            = scaleDimsFor(problem.mxsa(), problem.boundIndices()[0].a);
                        if(kBlocksA % tileK == 0 && mnA % swizzleTileMN == 0)
                            layoutA = MxScaleStorageLayout::Tile32x8;
                    }

                    if(problem.mxBlockB() > 0 && MiK % problem.mxBlockB() == 0)
                    {
                        auto const [kBlocksB, mnB]
                            = scaleDimsFor(problem.mxsb(), problem.boundIndices()[0].b);
                        if(kBlocksB % tileK == 0 && mnB % swizzleTileMN == 0)
                            layoutB = MxScaleStorageLayout::Tile32x8;
                    }
                }
            }
            else if(m_mxScaleFormat > 0
                    && m_mxScaleLayout == MxScaleStorageLayout::FastDimensionTiles)
            {
                if(problem.mxBlockA() > 0)
                    layoutA = MxScaleStorageLayout::FastDimensionTiles;
                if(problem.mxBlockB() > 0)
                    layoutB = MxScaleStorageLayout::FastDimensionTiles;
            }

            // We pass cpuInput.valid (host) pointers because the CPU reference
            // path needs those bytes host-side anyway.
            auto initOneMXSide = [&](int                     dataTensorEnum,
                                     int                     scaleTensorEnum,
                                     TensorDescriptor const& dataDesc,
                                     TensorDescriptor const& scaleDesc,
                                     size_t                  mxBlock,
                                     rocisa::DataType        scaleEltType,
                                     bool                    isMatrixA,
                                     MxScaleStorageLayout    swizzleLayout,
                                     bool*                   preswizzledFlag) {
                if(abFromInitArray && dataDesc.dataType() != rocisa::DataType::Float8
                   && dataDesc.dataType() != rocisa::DataType::BFloat8
                   && dataDesc.dataType() != rocisa::DataType::Float4)
                    throw std::runtime_error(
                        "mx-data-generator=0 supports only Float8/BFloat8/Float4 MX data, got "
                        + TensileLite::ToString(dataDesc.dataType()));

                // Distinguish cached inputs, canonical host regeneration, and a GPU-only
                // scale swizzle rebuild. The
                // problem-level calls (no solution yet) are covered by cpu_data_init.
                struct SideOutcome
                {
                    const char*             name = nullptr;
                    TimingClock::time_point start;
                    bool                    enabled;
                    ~SideOutcome()
                    {
                        if(name && enabled)
                            recordTimingSince(name, start);
                    }
                } sideOutcome{nullptr, TimingClock::now(), m_currentSolution != nullptr};
                auto         rows       = dataDesc.sizes()[0];
                auto         cols       = dataDesc.sizes()[1];
                auto         stride     = dataDesc.strides()[1];
                size_t const batchCount = dataDesc.sizes().size() > 2 ? dataDesc.sizes()[2] : 1;

                auto& pristineData  = m_vdata[dataTensorEnum].pristine[dataDesc.dataType()];
                auto& pristineScale = m_vdata[scaleTensorEnum].pristine[scaleEltType];

                // prepareGPUInputs() runs once per solution, so without this
                // the generator re-runs for every solution on identical input.
                // Same idea as the non-MX initDescriptor check below.
                bool const descriptorsUnchanged = pristineData.initDescriptor.size() == 1
                                                  && pristineScale.initDescriptor.size() == 1
                                                  && pristineData.initDescriptor[0] == dataDesc
                                                  && pristineScale.initDescriptor[0] == scaleDesc;

                auto const cachedSwizzled = m_mxSwizzledDescriptor.find(scaleTensorEnum);
                bool const hasMatchingSwizzledScale
                    = swizzleLayout != MxScaleStorageLayout::Natural
                      && cachedSwizzled != m_mxSwizzledDescriptor.end()
                      && cachedSwizzled->second == scaleDesc;

                // A canonical-only upload means gpuInput.valid no longer holds a
                // trustworthy swizzled scale for this tensor, so clear the cache tag
                // before any later reuse decision observes stale metadata.
                if(swizzleLayout == MxScaleStorageLayout::Natural)
                    m_mxSwizzledDescriptor.erase(scaleTensorEnum);

                // gfx950 can skip regeneration only when the descriptor is unchanged
                // and any required preswizzled copy is already known to match this
                // scale descriptor. When that cache hit happens, remember that
                // gpuInput.valid already contains the solution-ready layout.
                if(descriptorsUnchanged
                   && (swizzleLayout == MxScaleStorageLayout::Natural || hasMatchingSwizzledScale))
                {
                    if(hasMatchingSwizzledScale)
                        *preswizzledFlag = true;
                    sideOutcome.name = "pre_solution_mx_side_cache_hit";
                    return;
                }

                sideOutcome.name = descriptorsUnchanged ? "pre_solution_mx_side_swizzle_rebuild"
                                                        : "pre_solution_mx_side_host_regenerate";
                if(!descriptorsUnchanged)
                    ++m_inputEpoch;
                size_t scaleBatchStrideBytes = 0;
                if(batchCount > 1)
                    scaleBatchStrideBytes = scaleDesc.strides()[scaleDesc.sizes().size() - 1];
                auto mxScaleBatchOutput =
                    [](void* buffer, size_t bufferBytes, size_t offset, size_t batchBytes) {
                        if(offset > bufferBytes)
                            throw std::invalid_argument(
                                "MX output offset exceeds host buffer capacity.");
                        if(bufferBytes == 0)
                            return std::span<uint8_t>{};
                        if(buffer == nullptr)
                            throw std::invalid_argument("MX scale output buffer is null.");
                        size_t capacity = bufferBytes - offset;
                        if(batchBytes != 0)
                            capacity = std::min(capacity, batchBytes);
                        return std::span<uint8_t>(static_cast<uint8_t*>(buffer) + offset, capacity);
                    };

                auto dataInitMode  = m_vdata[dataTensorEnum].init;
                auto scaleInitMode = m_vdata[scaleTensorEnum].init;
                auto effectiveScaleInitMode
                    = abFromInitArray || canDecoupleMXScaleInit(dataInitMode, scaleInitMode)
                          ? scaleInitMode
                          : dataInitMode;

                if(!descriptorsUnchanged && scaleDesc.totalAllocatedBytes() != 0)
                {
                    if(!pristineScale.cpuInput.valid)
                        throw std::invalid_argument("TensileLite MX scale buffer is null.");
                    std::memset(
                        pristineScale.cpuInput.valid.get(), 0x00, scaleDesc.totalAllocatedBytes());
                }

                const auto dataType           = toHostNumericsScalarType(dataDesc.dataType());
                const auto completeDataLayout = hostnumericsLayout(dataDesc);
                if(completeDataLayout.shape().rank() < 2)
                    throw std::invalid_argument("TensileLite MX data must have rank at least two.");
                const size_t dataBytes = dataDesc.totalAllocatedBytes();
                if(dataBytes != 0 && !pristineData.cpuInput.valid)
                    throw std::invalid_argument("TensileLite MX data buffer is null.");
                const auto dataStorage = std::span<std::byte>(
                    static_cast<std::byte*>(pristineData.cpuInput.valid.get()), dataBytes);
                const uint64_t operandSeed
                    = m_initializationSeed
                      + stableDataInitializationStream(m_vdata[dataTensorEnum].name);

                auto const boundIdx
                    = isMatrixA ? problem.boundIndices()[0].a : problem.boundIndices()[0].b;
                auto const freeIdx
                    = isMatrixA ? problem.freeIndicesA()[0].i : problem.freeIndicesB()[0].i;
                bool const kFast = boundIdx == 0;
                // Free-dimension extent of one 2D scaling tile; 1 is the 1D layout.
                size_t const mxBlockFree = std::max<size_t>(
                    1, isMatrixA ? problem.mxBlockFreeA() : problem.mxBlockFreeB());
                if(mxBlockFree > 1 && abFromInitArray)
                    throw std::runtime_error(
                        "mx-data-generator=0 is not supported with MXBlockFree > 1");
                // gfx950 has no in-device 2D scale layout; gfx1250 permutes the tiled scales
                // like 1D scales.
                if(mxBlockFree > 1 && swizzleLayout != MxScaleStorageLayout::Natural
                   && swizzleLayout != MxScaleStorageLayout::FastDimensionTiles)
                    throw std::runtime_error("MXScaleFormat pre-swizzle is not supported with "
                                             "MXBlockFree > 1 except GFX1250 InMemorySwizzle.");
                bool const varyScaleTiles = mxBlockFree > 1
                                            && hostnumerics::detail::isUnsignedExponentScale(
                                                toHostNumericsMxScaleType(scaleEltType))
                                            && IsRandomLike(effectiveScaleInitMode);
                auto const paddedScaleShape = roc::hostnumerics::Shape{
                    kFast ? scaleDesc.sizes()[freeIdx] : scaleDesc.sizes()[boundIdx],
                    kFast ? scaleDesc.sizes()[boundIdx] : scaleDesc.sizes()[freeIdx]};
                std::vector<std::byte> gpuScaleStorage;
                size_t                 gpuScaleBytesPerBatch = 0;
                for(size_t b = 0; b < batchCount; b++)
                {
                    auto       scaleOutput = mxScaleBatchOutput(pristineScale.cpuInput.valid.get(),
                                                          scaleDesc.totalAllocatedBytes(),
                                                          b * scaleBatchStrideBytes,
                                                          scaleBatchStrideBytes);
                    const auto canonicalScaleLayout
                        = roc::hostnumerics::Layout::contiguousLastDimensionFastest(
                            paddedScaleShape);
                    const auto canonicalSize = paddedScaleShape.elementCount();
                    if(scaleOutput.size() < canonicalSize)
                        throw std::invalid_argument(
                            "TensileLite canonical scale buffer is too small.");
                    auto canonicalScales
                        = roc::hostnumerics::Tensor::shareExternalMutableBackingStorage(
                            toHostNumericsMxScaleType(scaleEltType),
                            canonicalScaleLayout,
                            pristineScale.cpuInput.valid,
                            std::as_writable_bytes(scaleOutput.first(canonicalSize)));
                    if(!descriptorsUnchanged)
                    {
                        std::vector<size_t> batchCoordinates(completeDataLayout.shape().rank(), 0);
                        ptrdiff_t           batchOffset = completeDataLayout.offset();
                        if(batchCoordinates.size() > 2)
                        {
                            batchCoordinates[2] = b;
                            std::vector<size_t> batchAddressShape(batchCoordinates.size(), 1);
                            batchAddressShape[2] = completeDataLayout.shape()[2];
                            std::vector<ptrdiff_t> batchAddressStrides(batchCoordinates.size(), 0);
                            batchAddressStrides[2] = completeDataLayout.stride(2);
                            const auto offset
                                = roc::hostnumerics::Layout(
                                      roc::hostnumerics::Shape(std::move(batchAddressShape)),
                                      std::move(batchAddressStrides),
                                      completeDataLayout.offset())
                                      .elementOffset(batchCoordinates);
                            if(!offset)
                                throw std::runtime_error(offset.error().message());
                            batchOffset = *offset;
                        }
                        auto dataOutput
                            = roc::hostnumerics::Tensor::shareExternalMutableBackingStorage(
                                dataType,
                                roc::hostnumerics::Layout(
                                    roc::hostnumerics::Shape{rows, cols},
                                    {completeDataLayout.stride(0), completeDataLayout.stride(1)},
                                    batchOffset),
                                pristineData.cpuInput.valid,
                                dataStorage);
                        const size_t seedBatch = completeDataLayout.shape().rank() > 2
                                                         && completeDataLayout.stride(2) == 0
                                                     ? 0
                                                     : b;
                        auto         generated = hostnumerics::detail::generateMxData(
                            dataDesc.dataType(),
                            scaleEltType,
                            roc::hostnumerics::Shape{rows, cols},
                            stride,
                            kFast ? 0 : 1,
                            mxBlock,
                            dataInitMode,
                            effectiveScaleInitMode,
                            operandSeed + seedBatch,
                            abFromInitArray,
                            isMatrixA ? 0 : 1,
                            seedBatch);
                        dataOutput.copyLogicalElementsFrom(generated.data);
                        auto scales = generated.scales;
                        if(mxBlockFree > 1)
                        {
                            const size_t freeAxis = kFast ? 0 : 1;
                            scales = hostnumerics::detail::tileMxScalesAlongFreeDimension(
                                scales, freeAxis, mxBlockFree);
                            if(varyScaleTiles)
                                scales = hostnumerics::detail::varyMxScaleTiles(scales, freeAxis);
                        }
                        canonicalScales.copyLogicalElementsFrom(
                            scales.copyWithZeroPadding(paddedScaleShape));
                    }

                    if(swizzleLayout != MxScaleStorageLayout::Natural
                       && pristineScale.gpuInput.valid)
                    {
                        // The gfx950 ABI always packs [MN, K blocks]; the CPU
                        // reference keeps the operand's canonical scale orientation.
                        const auto scalesForDevice
                            = swizzleLayout == MxScaleStorageLayout::Tile32x8 && !kFast
                                  ? canonicalScales.copyWithPermutedDimensions(
                                      roc::hostnumerics::Permutation{1, 0})
                                  : canonicalScales;
                        if(swizzleLayout == MxScaleStorageLayout::FastDimensionTiles
                           && mxBlock != 16 && mxBlock != 32 && mxBlock != 128)
                            throw std::runtime_error("Fast dimension scale tiles require a block "
                                                     "size of 16, 32 or 128.");
                        using roc::hostnumerics::amd_gpu_layout::MxScaleStoragePlan;
                        const std::array<size_t, 2> scaleShape{scalesForDevice.shape()[0],
                                                               scalesForDevice.shape()[1]};
                        const auto scalePlan = swizzleLayout == MxScaleStorageLayout::Tile32x8
                                                   ? MxScaleStoragePlan::tile32x8(scaleShape)
                                                   : MxScaleStoragePlan::fastDimensionTiles(
                                                       scaleShape, 128 / mxBlock);
                        auto       physicalScale
                            = roc::hostnumerics::amd_gpu_layout::copyMxScaleStorageToPhysicalLayout(
                                scalesForDevice.rawEncodedBackingStorage().data(),
                                scalesForDevice.rawEncodedBackingStorage().size(),
                                scalePlan);
                        if(b == 0)
                        {
                            gpuScaleBytesPerBatch = physicalScale.size();
                            if(gpuScaleBytesPerBatch != 0
                               && batchCount
                                      > std::numeric_limits<size_t>::max() / gpuScaleBytesPerBatch)
                                throw std::overflow_error(
                                    "TensileLite MX scale batch storage overflow.");
                            gpuScaleStorage.resize(gpuScaleBytesPerBatch * batchCount);
                        }
                        else if(physicalScale.size() != gpuScaleBytesPerBatch)
                        {
                            throw std::logic_error(
                                "TensileLite MX scale layout size changed between batches.");
                        }
                        if(!physicalScale.empty())
                            std::memcpy(gpuScaleStorage.data() + b * gpuScaleBytesPerBatch,
                                        physicalScale.data(),
                                        physicalScale.size());
                    }
                }

                if(!gpuScaleStorage.empty())
                {
                    if(gpuScaleStorage.size() > scaleDesc.totalAllocatedBytes())
                        throw std::invalid_argument(
                            "TensileLite MX physical scale storage exceeds its allocation.");
                    invalidateGPUValid(pristineScale);
                    m_mxSwizzledDescriptor.erase(scaleTensorEnum);
                    HIP_CHECK_EXC(hipMemcpy(pristineScale.gpuInput.valid.get(),
                                            gpuScaleStorage.data(),
                                            gpuScaleStorage.size(),
                                            hipMemcpyHostToDevice));
                    // Record that gpuInput.valid now contains a verified swizzled
                    // scale for this exact descriptor, so later solution passes can
                    // reuse it without re-permuting host data.
                    m_mxSwizzledDescriptor[scaleTensorEnum] = scaleDesc;
                    *preswizzledFlag                        = true;
                }
                if(pristineData.initDescriptor.size() == 1)
                    pristineData.initDescriptor[0] = dataDesc;
                if(pristineScale.initDescriptor.size() == 1)
                    pristineScale.initDescriptor[0] = scaleDesc;
            };

            // Warn when --init-mx-a/b differs from data init in a way Phase 1
            // cannot honour (e.g. Random scale with Bounded data, Trig/Serial).
            static std::atomic<bool> warnedScaleInitUnsupported{false};
            auto warnIfScaleInitUnsupported = [&](int dataTensorEnum, int scaleTensorEnum) {
                if(abFromInitArray || warnedScaleInitUnsupported.load(std::memory_order_relaxed))
                    return;
                auto const& dataInit  = m_vdata[dataTensorEnum].init;
                auto const& scaleInit = m_vdata[scaleTensorEnum].init;
                if(hostnumerics::detail::isMaf(dataInit)
                   || canDecoupleMXScaleInit(dataInit, scaleInit))
                    return;
                bool expected = false;
                if(!warnedScaleInitUnsupported.compare_exchange_strong(
                       expected, true, std::memory_order_relaxed))
                    return;
                std::cerr << "Warning: --init-" << m_vdata[scaleTensorEnum].name << "="
                          << ToString(scaleInit) << " cannot be decoupled from --init-"
                          << m_vdata[dataTensorEnum].name << "=" << ToString(dataInit)
                          << " for MX generation; scale init is ignored. "
                          << "A distinct scale initializer must select a constant scale "
                             "(Zero, One, Two, Max, Inf, or BadOutput). "
                             "This warning is shown once per process."
                          << std::endl;
            };

            // MX sides go through initOneMXSide (which throws for unsupported
            // data/scale combinations); non-MX sides reuse the default initArray
            // path so buffers don't stay uninitialised.
            if(isMXTensor(problem.a(), problem.mxBlockA()))
            {
                warnIfScaleInitUnsupported(ContractionProblemGemm::TENSOR::A,
                                           ContractionProblemGemm::TENSOR::MXSA);
                initOneMXSide(ContractionProblemGemm::TENSOR::A,
                              ContractionProblemGemm::TENSOR::MXSA,
                              problem.a(),
                              problem.mxsa(),
                              problem.mxBlockA(),
                              problem.mxTypeA(),
                              /*isMatrixA=*/true,
                              layoutA,
                              &m_mxPreswizzledA);
            }
            else
            {
                // A is non-MX: seed via the default initArray path so it doesn't
                // get skipped by the MX-aware default loop.
                if(m_mxDataGenerator == 1)
                    initNonMXSideWithMXGenerator(ContractionProblemGemm::TENSOR::A,
                                                 ContractionProblemGemm::TENSOR::MXSA,
                                                 problem.a(),
                                                 problem.transA(),
                                                 /*isMatrixA=*/true);
                else
                    initTensorFromDefault(ContractionProblemGemm::TENSOR::A);
                if(problem.mxBlockA() > 0)
                    initTensorFromDefault(ContractionProblemGemm::TENSOR::MXSA);
            }

            if(isMXTensor(problem.b(), problem.mxBlockB()))
            {
                warnIfScaleInitUnsupported(ContractionProblemGemm::TENSOR::B,
                                           ContractionProblemGemm::TENSOR::MXSB);
                initOneMXSide(ContractionProblemGemm::TENSOR::B,
                              ContractionProblemGemm::TENSOR::MXSB,
                              problem.b(),
                              problem.mxsb(),
                              problem.mxBlockB(),
                              problem.mxTypeB(),
                              /*isMatrixA=*/false,
                              layoutB,
                              &m_mxPreswizzledB);
            }
            else
            {
                // B is non-MX: same fallback as the A side.
                if(m_mxDataGenerator == 1)
                    initNonMXSideWithMXGenerator(ContractionProblemGemm::TENSOR::B,
                                                 ContractionProblemGemm::TENSOR::MXSB,
                                                 problem.b(),
                                                 problem.transB(),
                                                 /*isMatrixA=*/false);
                else
                    initTensorFromDefault(ContractionProblemGemm::TENSOR::B);
                if(problem.mxBlockB() > 0)
                    initTensorFromDefault(ContractionProblemGemm::TENSOR::MXSB);
            }
        }
        void DataInitialization::initNonMXSideWithMXGenerator(int dataTensorEnum,
                                                              int scaleTensorEnum,
                                                              TensorDescriptor const& dataDesc,
                                                              bool                    transposed,
                                                              bool                    isMatrixA)
        {
            if(hostnumerics::detail::isMaf(m_vdata[dataTensorEnum].init))
            {
                auto& pristine = m_vdata[dataTensorEnum].pristine[dataDesc.dataType()];
                if(pristine.initDescriptor[0] != dataDesc)
                {
                    initializeHostBufferWithHostNumerics(
                        dataDesc.dataType(),
                        m_vdata[dataTensorEnum].init,
                        pristine.cpuInput.valid.get(),
                        dataDesc,
                        {m_initializationSeed,
                         stableDataInitializationStream(isMatrixA ? "A" : "B")});
                    pristine.initDescriptor[0] = dataDesc;
                }
                return;
            }
            if(dataDesc.dataType() != rocisa::DataType::Float8
               && dataDesc.dataType() != rocisa::DataType::BFloat8)
                throw std::runtime_error(
                    "mx-data-generator=1 supports only Float8/BFloat8 non-MX A/B, got "
                    + TensileLite::ToString(dataDesc.dataType()));
            auto& pristine = m_vdata[dataTensorEnum].pristine[dataDesc.dataType()];
            if(pristine.initDescriptor[0] == dataDesc)
                return;
            pristine.initDescriptor[0] = dataDesc;
            ++m_inputEpoch;
            const size_t   batchCount = dataDesc.sizes().size() > 2 ? dataDesc.sizes()[2] : 1;
            const size_t   batchBytes = batchCount > 1 ? multiplyElementSize(dataDesc.strides()[2],
                                                                           dataDesc.elementBytes())
                                                       : 0;
            const auto     layout     = hostnumericsLayout(dataDesc);
            const size_t   blockAxis  = isMatrixA ? (transposed ? 0 : 1) : (transposed ? 1 : 0);
            const uint64_t seed       = m_initializationSeed
                                  + stableDataInitializationStream(m_vdata[dataTensorEnum].name);
            for(size_t batch = 0; batch < batchCount; ++batch)
            {
                const auto generated = hostnumerics::detail::generateMxData(
                    dataDesc.dataType(),
                    rocisa::DataType::E8,
                    roc::hostnumerics::Shape{dataDesc.sizes()[0], dataDesc.sizes()[1]},
                    dataDesc.strides()[1],
                    blockAxis,
                    // Match MXBlockA/B=32 so paired MX/non-MX runs get the same data.
                    32,
                    m_vdata[dataTensorEnum].init,
                    m_vdata[scaleTensorEnum].init,
                    seed + (batchBytes == 0 ? 0 : batch),
                    false);
                auto* output
                    = static_cast<std::byte*>(pristine.cpuInput.valid.get()) + batch * batchBytes;
                const auto destination
                    = roc::hostnumerics::Tensor::shareExternalMutableBackingStorage(
                        generated.data.type(),
                        roc::hostnumerics::Layout(
                            generated.data.shape(), {layout.stride(0), layout.stride(1)}, 0),
                        pristine.cpuInput.valid,
                        std::span<std::byte>(output,
                                             dataDesc.totalAllocatedBytes() - batch * batchBytes));
                destination.copyLogicalElementsFrom(generated.data);
            }
            pristine.initDescriptor[0] = dataDesc;
        }

        void DataInitialization::initializeConstantInputs(ContractionProblemGemm const& problem)
        {
            // Update constants if needed
            for(size_t i = 0; i < problem.constants().size(); i++)
            {
                auto& prop = m_cdata[i];
                if(prop.dataType != problem.constants()[i].dataType)
                {
                    prop.dataType             = problem.constants()[i].dataType;
                    auto assignGeneratedValue = [&]<typename T>() {
                        T value{};
                        initializeHostBufferWithHostNumerics(
                            prop.dataType,
                            prop.init,
                            &value,
                            TypeInfo<T>::Packing,
                            DataInitializationKey{m_initializationSeed,
                                                  stableDataInitializationStream(prop.name)},
                            prop.freeValue);
                        prop.value = value;
                    };
                    switch(prop.dataType)
                    {
                    case rocisa::DataType::Float:
                        assignGeneratedValue.template operator()<float>();
                        break;
                    case rocisa::DataType::Double:
                        assignGeneratedValue.template operator()<double>();
                        break;
                    case rocisa::DataType::Half:
                        assignGeneratedValue.template operator()<Half>();
                        break;
                    case rocisa::DataType::Int32:
                        assignGeneratedValue.template operator()<int32_t>();
                        break;
                    case rocisa::DataType::BFloat16:
                        assignGeneratedValue.template operator()<BFloat16>();
                        break;
                    case rocisa::DataType::Int8:
                        assignGeneratedValue.template operator()<int8_t>();
                        break;
                    case rocisa::DataType::ComplexFloat:
                        assignGeneratedValue.template operator()<std::complex<float>>();
                        break;
                    case rocisa::DataType::ComplexDouble:
                        assignGeneratedValue.template operator()<std::complex<double>>();
                        break;
                    case rocisa::DataType::Int8x4:
                        throw std::invalid_argument(
                            "Int8x4 constant initialization is unsupported.");
                    case rocisa::DataType::Float8:
                        assignGeneratedValue.template operator()<Float8>();
                        break;
                    case rocisa::DataType::BFloat8:
                        assignGeneratedValue.template operator()<BFloat8>();
                        break;
                    case rocisa::DataType::Float8_fnuz:
                        assignGeneratedValue.template operator()<Float8_fnuz>();
                        break;
                    case rocisa::DataType::BFloat8_fnuz:
                        assignGeneratedValue.template operator()<BFloat8_fnuz>();
                        break;
#ifndef _WIN32
                    case rocisa::DataType::Float6:
                        assignGeneratedValue.template operator()<Float6x32>();
                        break;
                    case rocisa::DataType::BFloat6:
                        assignGeneratedValue.template operator()<BFloat6x32>();
                        break;
                    case rocisa::DataType::Float4:
                        assignGeneratedValue.template operator()<Float4x2>();
                        break;
#endif // !_WIN32
                    case rocisa::DataType::E8:
                        assignGeneratedValue.template operator()<E8>();
                        break;
                    case rocisa::DataType::Int64:
                        assignGeneratedValue.template operator()<int64_t>();
                        break;
                    case rocisa::DataType::Int4:
                    case rocisa::DataType::E5M3:
                    case rocisa::DataType::XFloat32:
                    case rocisa::DataType::Count:
                    case rocisa::DataType::Float8BFloat8:
                    case rocisa::DataType::BFloat8Float8:
                    case rocisa::DataType::Float8BFloat8_fnuz:
                    case rocisa::DataType::BFloat8Float8_fnuz:
#ifdef _WIN32
                    case rocisa::DataType::Float6:
                    case rocisa::DataType::BFloat6:
                    case rocisa::DataType::Float4:
#endif // _WIN32
                        ;
                    }
                }
                if(Debug::Instance().printTensorInfo() && prop.dataType != rocisa::DataType::None)
                    std::cout << "Constant " << m_cdata[i].name << ". Type "
                              << DataTypeInfo::Get(prop.dataType).abbrev << std::endl;
            }
            return;
        }

        size_t DataInitialization::problemExtentElements(ContractionProblemGemm const& problem,
                                                         size_t                        i,
                                                         PristineUnit const&           p) const
        {
            // Grouped GEMMs lay their gemms out back to back (groupedGemmOffsets), and the
            // copies only see gemms[0]. MX scales: the GPU copy may hold one of several padded
            // swizzled layouts, sized differently from the allocation. Both keep the whole buffer.
            if(!p.groupedGemmOffsets.empty()
               || (i == ContractionProblemGemm::TENSOR::MXSA && problem.mxBlockA())
               || (i == ContractionProblemGemm::TENSOR::MXSB && problem.mxBlockB()))
                return p.maxElements;

            auto const& desc     = problem.tensors()[i];
            size_t      elements = desc.totalAllocatedElements();
            if((problem.swizzleTensorA() && i == ContractionProblemGemm::TENSOR::A)
               || (problem.swizzleTensorB() && i == ContractionProblemGemm::TENSOR::B))
            {
                // Same swizzle shape as the allocation in the constructor.
                size_t MiM_N = 16, MiK = 0, MiKv = 0, PackK = 0;
                detail::calculateKforSwizzling(desc.dataType(), MiK, MiKv, PackK);
                elements = std::max(elements,
                                    detail::getSwizzledTensorNumAllocatedElements(
                                        desc, MiM_N, MiK, PackK, /*padTo64Bytes=*/true));
            }
            return std::min(elements, p.maxElements);
        }

        void DataInitialization::copyInputs(std::vector<void*>&               ptrs,
                                            std::vector<void**>&              batchPtrs,
                                            std::vector<size_t>&              maxElements,
                                            std::vector<std::vector<size_t>>& offsets,
                                            ContractionProblemGemm const&     problem,
                                            hipMemcpyKind                     kind,
                                            bool                              copyWholeBuffers)
        {
            ptrs.clear();
            batchPtrs.clear();
            maxElements.clear();
            if(m_curBoundsCheck == BoundsCheckMode::NaN)
            {
                for(size_t i = 0; i < m_vdata.size(); i++)
                {
                    void* ptr  = nullptr;
                    auto& desc = problem.tensors()[i];
                    auto  it   = m_vdata[i].pristine.find(desc.dataType());
                    if(it != m_vdata[i].pristine.end())
                    {
                        auto& p = it->second;
                        if(kind == hipMemcpyHostToHost)
                            ptr = copyBadInputBuffers(desc,
                                                      p.cpuInput.current.get(),
                                                      p.cpuInput.valid.get(),
                                                      p.cpuInput.bad.get(),
                                                      p.maxElements,
                                                      kind);
                        else if(kind == hipMemcpyHostToDevice)
                            ptr = copyBadInputBuffers(desc,
                                                      p.gpuInput.current.get(),
                                                      p.cpuInput.valid.get(),
                                                      p.cpuInput.bad.get(),
                                                      p.maxElements,
                                                      kind);
                        else if(kind == hipMemcpyDeviceToDevice)
                            ptr = copyBadInputBuffers(desc,
                                                      p.gpuInput.current.get(),
                                                      p.gpuInput.valid.get(),
                                                      p.gpuInput.bad.get(),
                                                      p.maxElements,
                                                      kind);
                        ptrs.push_back(ptr);
                        batchPtrs.push_back(p.getInputByKind(kind).batch.get());
                        maxElements.push_back(p.maxElements);
                        offsets.push_back(p.groupedGemmOffsets);
                    }
                    else
                    {
                        ptrs.push_back(nullptr);
                        batchPtrs.push_back(nullptr);
                        maxElements.push_back(0);
                        offsets.push_back(std::vector<size_t>());
                    }
                }
            }
            else if(m_curBoundsCheck == BoundsCheckMode::GuardPageBack)
            {
                for(size_t i = 0; i < m_vdata.size(); i++)
                {
                    void* ptr  = nullptr;
                    auto& desc = problem.tensors()[i];
                    auto  it   = m_vdata[i].pristine.find(desc.dataType());
                    if(it != m_vdata[i].pristine.end())
                    {
                        auto&     p = it->second;
                        ptrdiff_t swizzlePadding{-1};

                        if(problem.swizzleTensorA() && i == ContractionProblemGemm::TENSOR::A
                           || (problem.swizzleTensorB() && i == ContractionProblemGemm::TENSOR::B))
                        {
                            //TODO: support more swizzle types,
                            //      currently, if A then it means MiM = 16, if B then it means MiN = 16
                            size_t MiM_N = 16, MiK = 0, MiKv = 0, PackK = 0;
                            detail::calculateKforSwizzling(desc.dataType(), MiK, MiKv, PackK);
                            swizzlePadding
                                = detail::getSwizzledTensorNumAllocatedElements(
                                      desc, MiM_N, MiK, PackK, /*padTo64Bytes=*/true)
                                  - desc.totalAllocatedElements();
                        }

                        if(kind == hipMemcpyHostToHost)
                            ptr = copyNaNInputBuffers(desc,
                                                      p.cpuInput.current.get(),
                                                      p.cpuInput.valid.get(),
                                                      p.maxElements,
                                                      kind,
                                                      swizzlePadding);
                        else if(kind == hipMemcpyHostToDevice)
                            ptr = copyNaNInputBuffers(desc,
                                                      p.gpuInput.current.get(),
                                                      p.cpuInput.valid.get(),
                                                      p.maxElements,
                                                      kind,
                                                      swizzlePadding);
                        else if(kind == hipMemcpyDeviceToDevice)
                            ptr = copyNaNInputBuffers(desc,
                                                      p.gpuInput.current.get(),
                                                      p.gpuInput.valid.get(),
                                                      p.maxElements,
                                                      kind,
                                                      swizzlePadding);
                        ptrs.push_back(ptr);
                        batchPtrs.push_back(p.getInputByKind(kind).batch.get());
                        maxElements.push_back(p.maxElements);
                        offsets.push_back(p.groupedGemmOffsets);
                    }
                    else
                    {
                        ptrs.push_back(nullptr);
                        batchPtrs.push_back(nullptr);
                        maxElements.push_back(0);
                        offsets.push_back(std::vector<size_t>());
                    }
                }
            }
            else
            {
                for(size_t i = 0; i < m_vdata.size(); i++)
                {
                    void* ptr  = nullptr;
                    auto& desc = problem.tensors()[i];
                    auto  it   = m_vdata[i].pristine.find(desc.dataType());
                    if(it != m_vdata[i].pristine.end())
                    {
                        auto&        p        = it->second;
                        size_t const elements = copyWholeBuffers
                                                    ? p.maxElements
                                                    : problemExtentElements(problem, i, p);
                        if(kind == hipMemcpyHostToHost)
                            ptr = copyInputBuffers(desc,
                                                   p.cpuInput.current.get(),
                                                   p.cpuInput.valid.get(),
                                                   elements,
                                                   kind);
                        else if(kind == hipMemcpyHostToDevice)
                            ptr = copyInputBuffers(desc,
                                                   p.gpuInput.current.get(),
                                                   p.cpuInput.valid.get(),
                                                   elements,
                                                   kind);
                        else if(kind == hipMemcpyDeviceToDevice)
                            ptr = copyInputBuffers(desc,
                                                   p.gpuInput.current.get(),
                                                   p.gpuInput.valid.get(),
                                                   elements,
                                                   kind);
                        if(ptr == nullptr)
                        {
                            std::runtime_error("output ptr is null when copy input");
                        }
                        ptrs.push_back(ptr);
                        batchPtrs.push_back(p.getInputByKind(kind).batch.get());
                        maxElements.push_back(p.maxElements);
                        offsets.push_back(p.groupedGemmOffsets);
                    }
                    else
                    {
                        ptrs.push_back(nullptr);
                        batchPtrs.push_back(nullptr);
                        maxElements.push_back(0);
                        offsets.push_back(std::vector<size_t>());
                    }
                }
            }
        }

        void DataInitialization::resetOutput(std::vector<void*>&               ptrs,
                                             std::vector<void**>&              batchPtrs,
                                             std::vector<size_t>&              maxElements,
                                             std::vector<std::vector<size_t>>& offsets,
                                             ContractionProblemGemm const&     problem,
                                             hipMemcpyKind                     kind)
        {
            for(size_t i = 0; i < m_vdata.size(); i++)
            {
                void* ptr  = nullptr;
                auto& desc = problem.tensors()[i];
                if(!desc.isOutput()) // Need init first
                    continue;
                auto it = m_vdata[i].pristine.find(desc.dataType());
                if(it != m_vdata[i].pristine.end())
                {
                    auto& p = it->second;
                    if(m_curBoundsCheck == BoundsCheckMode::NaN)
                    {
                        if(kind == hipMemcpyHostToHost)
                            ptr = copyBadInputBuffers(desc,
                                                      p.cpuInput.current.get(),
                                                      p.cpuInput.valid.get(),
                                                      p.cpuInput.bad.get(),
                                                      p.maxElements,
                                                      kind);
                        else if(kind == hipMemcpyHostToDevice)
                            ptr = copyBadInputBuffers(desc,
                                                      p.gpuInput.current.get(),
                                                      p.cpuInput.valid.get(),
                                                      p.cpuInput.bad.get(),
                                                      p.maxElements,
                                                      kind);
                        else if(kind == hipMemcpyDeviceToDevice)
                            ptr = copyBadInputBuffers(desc,
                                                      p.gpuInput.current.get(),
                                                      p.gpuInput.valid.get(),
                                                      p.gpuInput.bad.get(),
                                                      p.maxElements,
                                                      kind);
                    }
                    else if(m_curBoundsCheck == BoundsCheckMode::GuardPageBack)
                    {
                        if(kind == hipMemcpyHostToHost)
                            ptr = copyNaNInputBuffers(desc,
                                                      p.cpuInput.current.get(),
                                                      p.cpuInput.valid.get(),
                                                      p.maxElements,
                                                      kind);
                        else if(kind == hipMemcpyHostToDevice)
                            ptr = copyNaNInputBuffers(desc,
                                                      p.gpuInput.current.get(),
                                                      p.cpuInput.valid.get(),
                                                      p.maxElements,
                                                      kind);
                        else if(kind == hipMemcpyDeviceToDevice)
                            ptr = copyNaNInputBuffers(desc,
                                                      p.gpuInput.current.get(),
                                                      p.gpuInput.valid.get(),
                                                      p.maxElements,
                                                      kind);
                    }
                    else
                    {
                        size_t const elements = problemExtentElements(problem, i, p);
                        if(kind == hipMemcpyHostToHost)
                            ptr = copyInputBuffers(desc,
                                                   p.cpuInput.current.get(),
                                                   p.cpuInput.valid.get(),
                                                   elements,
                                                   kind);
                        else if(kind == hipMemcpyHostToDevice)
                            ptr = copyInputBuffers(desc,
                                                   p.gpuInput.current.get(),
                                                   p.cpuInput.valid.get(),
                                                   elements,
                                                   kind);
                        else if(kind == hipMemcpyDeviceToDevice)
                            ptr = copyInputBuffers(desc,
                                                   p.gpuInput.current.get(),
                                                   p.gpuInput.valid.get(),
                                                   elements,
                                                   kind);
                    }
                    if(ptr == nullptr)
                    {
                        throw std::runtime_error("output ptr is null when copy input");
                    }
                    ptrs[i]        = ptr;
                    batchPtrs[i]   = p.getInputByKind(kind).batch.get();
                    maxElements[i] = p.maxElements;
                    offsets[i]     = p.groupedGemmOffsets;
                }
                else
                {
                    ptrs[i]        = nullptr;
                    batchPtrs[i]   = nullptr;
                    maxElements[i] = 0;
                    offsets[i].clear();
                }
            }
        }

        void DataInitialization::copyValidToGPUBuffer(ContractionProblemGemm const& problem)
        {
            for(size_t i = 0; i < m_vdata.size(); i++)
            {
                bool needSwizzle
                    = (problem.swizzleTensorA() && i == ContractionProblemGemm::TENSOR::A)
                      || (problem.swizzleTensorB() && i == ContractionProblemGemm::TENSOR::B);
                bool needMXSwizzle
                    = (problem.mxBlockA() && (i == ContractionProblemGemm::TENSOR::MXSA))
                      || (problem.mxBlockB() && (i == ContractionProblemGemm::TENSOR::MXSB));
                //Copy swizzle tensor would be in copySwizzledToGPUBuffer
                if(needSwizzle || needMXSwizzle)
                    continue;
                auto& desc = problem.tensors()[i];
                auto  it   = m_vdata[i].pristine.find(desc.dataType());
                if(it == m_vdata[i].pristine.end())
                    continue;
                auto& p = m_vdata[i].pristine[desc.dataType()];
                if(p.gpuInput.valid.get() == nullptr || p.cpuInput.valid.get() == nullptr)
                    continue;
                uploadValidToGPU(desc, p, problemExtentElements(problem, i, p));
            }
        }

        void* DataInitialization::uploadValidToGPU(TensorDescriptor const& desc,
                                                   PristineUnit&           p,
                                                   size_t                  elements)
        {
            if(p.gpuValidEpoch == m_inputEpoch && p.gpuValidElements >= elements)
            {
                if(m_verifyUploadSkip)
                {
                    size_t const         bytes = multiplyElementSize(elements, desc.elementBytes());
                    std::vector<uint8_t> onGPU(bytes);
                    HIP_CHECK_EXC(hipMemcpy(
                        onGPU.data(), p.gpuInput.valid.get(), bytes, hipMemcpyDeviceToHost));
                    if(std::memcmp(onGPU.data(), p.cpuInput.valid.get(), bytes) != 0)
                        throw std::runtime_error(
                            "Stale GPU input " + desc.getName()
                            + ": DataInitialization skipped its upload because the GPU copy is "
                              "tagged with the current input epoch, but it differs from the host "
                              "data. A writer of gpuInput.valid does not update the tag, a "
                              "writer of cpuInput.valid is missing an epoch bump, or a kernel "
                              "wrote out of bounds into this buffer.");
                    ++m_verifiedUploadSkips;
                }
                return p.gpuInput.valid.get();
            }

            // Unknown until the copy has completed.
            invalidateGPUValid(p);
            void* ptr = copyInputBuffers(desc,
                                         p.gpuInput.valid.get(),
                                         p.cpuInput.valid.get(),
                                         elements,
                                         hipMemcpyHostToDevice);

            p.gpuValidEpoch    = m_inputEpoch;
            p.gpuValidElements = elements;
            return ptr;
        }

        void DataInitialization::copySwizzledToGPUBuffer(ContractionProblemGemm const& problem)
        {
            for(size_t i = 0; i < m_vdata.size(); i++)
            {
                auto& desc = problem.tensors()[i];
                auto  it   = m_vdata[i].pristine.find(desc.dataType());
                if(it == m_vdata[i].pristine.end())
                    continue;
                auto& p = m_vdata[i].pristine[desc.dataType()];
                if(p.gpuInput.valid.get() == nullptr || p.cpuInput.valid.get() == nullptr)
                    continue;

                bool needSwizzle
                    = (problem.swizzleTensorA() && i == ContractionProblemGemm::TENSOR::A)
                      || (problem.swizzleTensorB() && i == ContractionProblemGemm::TENSOR::B);

                bool   needMXSwizzle = false;
                bool   unrollMajor   = false;
                size_t MX            = 0;
                if(i == ContractionProblemGemm::TENSOR::MXSA && problem.mxBlockA())
                {
                    needMXSwizzle = true;
                    unrollMajor   = (problem.freeIndicesA()[0].i != 0);
                    MX            = problem.mxBlockA();
                }
                else if(i == ContractionProblemGemm::TENSOR::MXSB && problem.mxBlockB())
                {
                    needMXSwizzle = true;
                    unrollMajor   = (problem.freeIndicesB()[0].i != 0);
                    MX            = problem.mxBlockB();
                }

                void* ptr{};

                if(needSwizzle)
                {
                    const bool subtile
                        = m_currentSolution && m_currentSolution->sizeMapping.useSubtileImpl;
                    const bool padTo64Bytes
                        = detail::swizzledKPadsTo64Bytes(desc.dataType(), subtile);
                    if(p.gpuValidEpoch == m_inputEpoch && p.swizzlePadsTo64Bytes == padTo64Bytes)
                        ptr = p.gpuInput.valid.get();
                    else
                    {
                        const auto geom = detail::swizzleStageGeometry(desc, padTo64Bytes);
                        auto       staged
                            = detail::stageSwizzledTensor(desc, p.cpuInput.valid.get(), geom);
                        invalidateGPUValid(p);
                        ptr                    = copyInputBuffers(desc,
                                               p.gpuInput.valid.get(),
                                               staged.data(),
                                               geom.totalNative,
                                               hipMemcpyHostToDevice);
                        p.gpuValidEpoch        = m_inputEpoch;
                        p.swizzlePadsTo64Bytes = padTo64Bytes;
                    }
                }
                else if(needMXSwizzle)
                {
                    // initializeMXData populates gpuInput.valid with the swizzled
                    // scale when arch + geometry allow; the picked solution can
                    // additionally request the canonical layout via
                    // problemType.mxScaleFormat == 0 (NoSwizzle), in which case
                    // we upload cpuInput.valid as-is even if a swizzled copy is
                    // available. Sentinel -1 means "no solution selected yet"
                    // (first prepareGPUInputs call per problem) and falls
                    // through to preswizzledAlready / canonical handling.
                    bool const isMXSA = (i == ContractionProblemGemm::TENSOR::MXSA);
                    bool const isMXSB = (i == ContractionProblemGemm::TENSOR::MXSB);
                    bool const preswizzledAlready
                        = (isMXSA && m_mxPreswizzledA) || (isMXSB && m_mxPreswizzledB);
                    int kernelMxScaleFormat = -1;
                    if(m_currentSolution != nullptr)
                        kernelMxScaleFormat = m_currentSolution->problemType.mxScaleFormat;
                    if(kernelMxScaleFormat == 0)
                    {
                        // The selected kernel explicitly wants canonical scales, so
                        // uploading cpuInput.valid must also invalidate any prior
                        // "gpuInput.valid is swizzled" cache state for this tensor,
                        // including the MFMA K that lets preSolution skip re-init.
                        m_mxSwizzledDescriptor.erase(i);
                        if(isMXSA)
                            m_mxPreswizzledA = false;
                        if(isMXSB)
                            m_mxPreswizzledB = false;
                        m_mxPreswizzleMiK = -1;
                        ptr = uploadValidToGPU(desc, p, p.maxElements);
                    }
                    else if(preswizzledAlready)
                    {
                        ptr = p.gpuInput.valid.get();
                    }
                    else if(auto mxIt = m_mxSwizzledDescriptor.find(i);
                            (m_mxScaleLayout == MxScaleStorageLayout::FastDimensionTiles
                             || m_mxScaleLayout == MxScaleStorageLayout::Tile32x8)
                            && mxIt != m_mxSwizzledDescriptor.end() && mxIt->second == desc)
                    {
                        // Already swizzled, and initOneMXSide kept the source bytes
                        // unchanged, so skip the host-side permute.
                        ptr = p.gpuInput.valid.get();
                    }

                    if(ptr == nullptr)
                    {
                        // We are about to rebuild a swizzled copy from canonical host
                        // data, so any previous descriptor tag is stale until the new
                        // transform completes and is written back to gpuInput.valid.
                        m_mxSwizzledDescriptor.erase(i);
                        invalidateGPUValid(p);

                        // Fallback K-dimension swizzle for the case where
                        // initializeMXData did NOT pre-produce a swizzled
                        // scale into gpuInput.valid (e.g. m_mxScaleLayout is
                        // None on this arch but the kernel still requests a
                        // swizzled scale format). gfx950 is excluded by the
                        // branches above. Batch dim (if present) goes at the
                        // front; pad/reshape/permute operate natively on N-D
                        // so all batches are processed at once.
                        using roc::hostnumerics::Shape;
                        using roc::hostnumerics::Tensor;

                        size_t batch = desc.sizes().size() > 2 ? desc.sizes()[2] : 1;

                        if(unrollMajor)
                        {
                            auto   unrolledSize = desc.sizes()[0];
                            auto   tiledSize    = desc.sizes()[1];
                            size_t dimk         = 128 / MX;
                            Tensor tmpTensor
                                = makeSwizzleTensor(desc.dataType(),
                                                    SwizzleTensorKind::MXScale,
                                                    Shape{batch, tiledSize, unrolledSize},
                                                    p.cpuInput.valid.get());
                            Shape paddedShape{
                                batch, tiledSize, (unrolledSize + dimk - 1) / dimk * dimk};

                            Tensor paddedTensor = tmpTensor.copyWithZeroPadding(paddedShape);
                            Tensor reshaped     = paddedTensor.reshapeSharingStorage(
                                Shape{batch, paddedShape[1], paddedShape[2] / dimk, dimk});
                            Tensor permuted = reshaped.copyWithPermutedDimensions(
                                unrollMajorMXSwizzlePermutation);
                            ptr = copySwizzleTensor(
                                desc, p.gpuInput.valid.get(), permuted, hipMemcpyHostToDevice);
                        }
                        else
                        {
                            auto   unrolledSize = desc.sizes()[1];
                            auto   tiledSize    = desc.sizes()[0];
                            size_t dimk         = 128 / MX;
                            Tensor tmpTensor
                                = makeSwizzleTensor(desc.dataType(),
                                                    SwizzleTensorKind::MXScale,
                                                    Shape{batch, unrolledSize, tiledSize},
                                                    p.cpuInput.valid.get());
                            Shape paddedShape{
                                batch, (unrolledSize + dimk - 1) / dimk * dimk, tiledSize};

                            Tensor paddedTensor = tmpTensor.copyWithZeroPadding(paddedShape);
                            Tensor reshaped     = paddedTensor.reshapeSharingStorage(
                                Shape{batch, paddedShape[1] / dimk, dimk, paddedShape[2]});
                            Tensor permuted = reshaped.copyWithPermutedDimensions(
                                tiledMajorMXSwizzlePermutation);
                            ptr = copySwizzleTensor(
                                desc, p.gpuInput.valid.get(), permuted, hipMemcpyHostToDevice);
                        }
                    }
                }
                else
                {
                    ptr = uploadValidToGPU(desc, p, problemExtentElements(problem, i, p));
                }

                if(ptr == nullptr)
                    std::__throw_runtime_error("error");
            }
        }

        template <typename T>
        void DataInitialization::setContractionInputs(std::vector<T*>&     ptrs,
                                                      std::vector<void**>& batchPtrs,
                                                      void*                ws,
                                                      std::vector<ConstDataInitProperties>& cdata,
                                                      std::vector<size_t> maxElements,
                                                      bool                isGPU,
                                                      ContractionInputs*  inputs)
        {
            inputs->a             = (void*)ptrs[ContractionProblemGemm::TENSOR::A];
            inputs->b             = (void*)ptrs[ContractionProblemGemm::TENSOR::B];
            inputs->c             = (void*)ptrs[ContractionProblemGemm::TENSOR::C];
            inputs->d             = (void*)ptrs[ContractionProblemGemm::TENSOR::D];
            inputs->e             = (void*)ptrs[ContractionProblemGemm::TENSOR::E];
            inputs->bias          = (void*)ptrs[ContractionProblemGemm::TENSOR::BIAS];
            inputs->gateResidual  = (void*)ptrs[ContractionProblemGemm::TENSOR::GATE_RESIDUAL];
            inputs->scaleA        = (void*)ptrs[ContractionProblemGemm::TENSOR::SCALEA];
            inputs->scaleB        = (void*)ptrs[ContractionProblemGemm::TENSOR::SCALEB];
            inputs->scaleC        = (void*)ptrs[ContractionProblemGemm::TENSOR::SCALEC];
            inputs->scaleD        = (void*)ptrs[ContractionProblemGemm::TENSOR::SCALED];
            inputs->scaleAlphaVec = (void*)ptrs[ContractionProblemGemm::TENSOR::SCALEALPHAVEC];
            inputs->mxsa          = (void*)ptrs[ContractionProblemGemm::TENSOR::MXSA];
            inputs->mxsb          = (void*)ptrs[ContractionProblemGemm::TENSOR::MXSB];
            inputs->metadata      = (unsigned char*)ptrs[ContractionProblemGemm::TENSOR::METADATA];
            inputs->Synchronizer  = (void*)ptrs[ContractionProblemGemm::TENSOR::Synchronizer];
            inputs->amaxD         = (void*)ptrs[ContractionProblemGemm::TENSOR::AMAXD];
            inputs->compressed    = (void*)ptrs[ContractionProblemGemm::TENSOR::COMPRESSED];
            inputs->a2aBuf        = (void*)ptrs[ContractionProblemGemm::TENSOR::A2A_BUF];

            inputs->batchA    = (void**)batchPtrs[ContractionProblemGemm::TENSOR::A];
            inputs->batchB    = (void**)batchPtrs[ContractionProblemGemm::TENSOR::B];
            inputs->batchC    = (void**)batchPtrs[ContractionProblemGemm::TENSOR::C];
            inputs->batchD    = (void**)batchPtrs[ContractionProblemGemm::TENSOR::D];
            inputs->batchBias = (void**)batchPtrs[ContractionProblemGemm::TENSOR::BIAS];
            inputs->batchGateResidual
                = (void**)batchPtrs[ContractionProblemGemm::TENSOR::GATE_RESIDUAL];

            inputs->gpu = isGPU;

            inputs->ws             = (void*)ws;
            inputs->alpha          = cdata[ContractionProblemGemm::CONST::ALPHA].value;
            inputs->beta           = cdata[ContractionProblemGemm::CONST::BETA].value;
            inputs->activationArgs = {cdata[ContractionProblemGemm::CONST::ACTALPHA].value,
                                      cdata[ContractionProblemGemm::CONST::ACTBETA].value};

            inputs->maxElements = maxElements;
        }

        void DataInitialization::setContractionGroupedInputs(
            std::vector<void*>&                     ptrs,
            std::vector<void**>&                    batchPtrs,
            void*                                   ws,
            std::vector<ConstDataInitProperties>&   cdata,
            bool                                    isGPU,
            ContractionProblemGemm const&           problem,
            std::vector<std::vector<size_t>> const& offsets,
            ContractionGroupedInputs*               inputs)
        {

            std::vector<uint8_t*> u8Ptr;
            for(auto p : ptrs)
            {
                u8Ptr.push_back((uint8_t*)p);
            }

            inputs->ws = ws;

            // Pre-size vector to avoid reallocation
            inputs->grouped.resize(offsets[0].size());

            for(int idx = 0; idx < offsets[0].size(); idx++)
            {
                ContractionInputs& unit = inputs->grouped[idx];

                std::vector<size_t> maxElements;
                for(size_t j = 0; j < offsets.size(); j++)
                {

                    if(offsets[j].size() != 0)
                    {
                        maxElements.push_back(offsets[j][idx]);
                    }
                    else
                    {
                        maxElements.push_back(0);
                    }
                }
                setContractionInputs(u8Ptr, batchPtrs, ws, cdata, maxElements, isGPU, &unit);

                u8Ptr[ContractionProblemGemm::TENSOR::A] += multiplyElementSize(
                    offsets[ContractionProblemGemm::TENSOR::A][idx], problem.a().elementBytes());
                u8Ptr[ContractionProblemGemm::TENSOR::B] += multiplyElementSize(
                    offsets[ContractionProblemGemm::TENSOR::B][idx], problem.b().elementBytes());
                u8Ptr[ContractionProblemGemm::TENSOR::C] += multiplyElementSize(
                    offsets[ContractionProblemGemm::TENSOR::C][idx], problem.c().elementBytes());
                u8Ptr[ContractionProblemGemm::TENSOR::D] += multiplyElementSize(
                    offsets[ContractionProblemGemm::TENSOR::D][idx], problem.d().elementBytes());
                if(u8Ptr[ContractionProblemGemm::TENSOR::E] != nullptr)
                {
                    u8Ptr[ContractionProblemGemm::TENSOR::E] += multiplyElementSize(
                        offsets[ContractionProblemGemm::TENSOR::E][idx],
                        problem.tensors()[ContractionProblemGemm::TENSOR::E].elementBytes());
                }
                if(u8Ptr[ContractionProblemGemm::TENSOR::BIAS] != nullptr)
                {
                    u8Ptr[ContractionProblemGemm::TENSOR::BIAS] += multiplyElementSize(
                        offsets[ContractionProblemGemm::TENSOR::BIAS][idx],
                        problem.tensors()[ContractionProblemGemm::TENSOR::BIAS].elementBytes());
                }
                if(u8Ptr[ContractionProblemGemm::TENSOR::SCALEA] != nullptr)
                {
                    u8Ptr[ContractionProblemGemm::TENSOR::SCALEA] += multiplyElementSize(
                        offsets[ContractionProblemGemm::TENSOR::SCALEA][idx],
                        problem.tensors()[ContractionProblemGemm::TENSOR::SCALEA].elementBytes());
                }
                if(u8Ptr[ContractionProblemGemm::TENSOR::SCALEB] != nullptr)
                {
                    u8Ptr[ContractionProblemGemm::TENSOR::SCALEB] += multiplyElementSize(
                        offsets[ContractionProblemGemm::TENSOR::SCALEB][idx],
                        problem.tensors()[ContractionProblemGemm::TENSOR::SCALEB].elementBytes());
                }
                if(u8Ptr[ContractionProblemGemm::TENSOR::SCALEC] != nullptr)
                {
                    u8Ptr[ContractionProblemGemm::TENSOR::SCALEC] += multiplyElementSize(
                        offsets[ContractionProblemGemm::TENSOR::SCALEC][idx],
                        problem.tensors()[ContractionProblemGemm::TENSOR::SCALEC].elementBytes());
                }
                if(u8Ptr[ContractionProblemGemm::TENSOR::SCALED] != nullptr)
                {
                    u8Ptr[ContractionProblemGemm::TENSOR::SCALED] += multiplyElementSize(
                        offsets[ContractionProblemGemm::TENSOR::SCALED][idx],
                        problem.tensors()[ContractionProblemGemm::TENSOR::SCALED].elementBytes());
                }
                if(u8Ptr[ContractionProblemGemm::TENSOR::SCALEALPHAVEC] != nullptr)
                {
                    u8Ptr[ContractionProblemGemm::TENSOR::SCALEALPHAVEC] += multiplyElementSize(
                        offsets[ContractionProblemGemm::TENSOR::SCALEALPHAVEC][idx],
                        problem.tensors()[ContractionProblemGemm::TENSOR::SCALEALPHAVEC]
                            .elementBytes());
                }
                if(u8Ptr[ContractionProblemGemm::TENSOR::Synchronizer] != nullptr)
                {
                    u8Ptr[ContractionProblemGemm::TENSOR::Synchronizer] += multiplyElementSize(
                        offsets[ContractionProblemGemm::TENSOR::Synchronizer][idx],
                        problem.tensors()[ContractionProblemGemm::TENSOR::Synchronizer]
                            .elementBytes());
                }
            }
        }

        // For GEMM only
        std::shared_ptr<ProblemInputs>
            DataInitialization::ConvertToProblemInputs(ContractionProblemGemm const& problem,
                                                       bool                          isGPU)
        {
            using std::static_pointer_cast;
            std::shared_ptr<ProblemInputs> result;
            if(m_groupedOffsets[0].empty())
            {
                auto inputs = new ContractionInputs();
                if(isGPU)
                    setContractionInputs(m_gpuPtrs,
                                         m_gpuBatchPtrs,
                                         m_workspacePristine.get(),
                                         m_cdata,
                                         m_maxElements,
                                         isGPU,
                                         inputs);
                else
                {
                    auto dummyBatchPtrs = std::vector<void**>(
                        ContractionProblemGemm::TENSOR::TENSOR_COUNT, nullptr);
                    setContractionInputs(m_cpuPtrs,
                                         dummyBatchPtrs,
                                         m_workspacePristine.get(),
                                         m_cdata,
                                         m_maxElements,
                                         isGPU,
                                         inputs);
                }
                result = static_pointer_cast<ProblemInputs>(
                    std::shared_ptr<ContractionInputs>(inputs));
            }
            else
            {
                auto inputs = new ContractionGroupedInputs();
                // Currently grouped gemm does not support batch, so we use a dummy batch vector here.
                auto dummyBatchPtrs
                    = std::vector<void**>(ContractionProblemGemm::TENSOR::TENSOR_COUNT, nullptr);
                if(isGPU)
                    setContractionGroupedInputs(m_gpuPtrs,
                                                dummyBatchPtrs,
                                                m_workspacePristine.get(),
                                                m_cdata,
                                                isGPU,
                                                problem,
                                                m_groupedOffsets,
                                                inputs);
                else
                    setContractionGroupedInputs(m_cpuPtrs,
                                                dummyBatchPtrs,
                                                m_workspacePristine.get(),
                                                m_cdata,
                                                isGPU,
                                                problem,
                                                m_groupedOffsets,
                                                inputs);
                result = static_pointer_cast<ProblemInputs>(
                    std::shared_ptr<ContractionGroupedInputs>(inputs));
            }
            return result;
        }

        static bool hasInput(ContractionInputs const& inputs, int32_t tensor)
        {
            switch(tensor)
            {
            case ContractionProblemGemm::TENSOR::A:
                return inputs.a != nullptr;
            case ContractionProblemGemm::TENSOR::B:
                return inputs.b != nullptr;
            case ContractionProblemGemm::TENSOR::C:
                return inputs.c != nullptr;
            case ContractionProblemGemm::TENSOR::D:
                return inputs.d != nullptr;
            case ContractionProblemGemm::TENSOR::E:
                return inputs.e != nullptr;
            case ContractionProblemGemm::TENSOR::SCALEA:
                return inputs.scaleA != nullptr;
            case ContractionProblemGemm::TENSOR::SCALEB:
                return inputs.scaleB != nullptr;
            case ContractionProblemGemm::TENSOR::BIAS:
                return inputs.bias != nullptr;
            case ContractionProblemGemm::TENSOR::SCALEALPHAVEC:
                return inputs.scaleAlphaVec != nullptr;
            case ContractionProblemGemm::TENSOR::METADATA:
                return inputs.metadata != nullptr;
            case ContractionProblemGemm::TENSOR::A2A_BUF:
                return inputs.a2aBuf != nullptr;
            default:
                return false;
            }
        }

        size_t getRotatingSize(ContractionProblemGemm const& problem,
                               ContractionInputs const&      inputs)
        {
            std::vector<size_t> sizes = getRotatingTensorSizes(
                problem, [&](int32_t t) { return hasInput(inputs, t); });
            return std::accumulate(sizes.begin(), sizes.end(), size_t(0));
        }

        void* copyRotatingInput(
            const void* src, void* dst, int64_t length, int64_t& dstOffset, hipStream_t stream)
        {
            if(src == nullptr)
                return nullptr;
            void* dstPos = (void*)((uint8_t*)dst + dstOffset);
            HIP_CHECK_EXC(hipMemcpyAsync(dstPos, src, length, hipMemcpyDeviceToDevice, stream));
            dstOffset += rotatingBytes(length);
            return dstPos;
        }

        ContractionInputs createRotatingInput(ContractionProblemGemm const& problem,
                                              ContractionInputs const&      inputs,
                                              void*                         rotatingPtr,
                                              int64_t&                      offset,
                                              hipStream_t                   stream)
        {
            ContractionInputs newInputs = inputs;
            newInputs.a                 = copyRotatingInput(
                newInputs.a,
                rotatingPtr,
                problem.tensors()[ContractionProblemGemm::TENSOR::A].totalAllocatedBytes(),
                offset,
                stream);
            newInputs.b = copyRotatingInput(
                newInputs.b,
                rotatingPtr,
                problem.tensors()[ContractionProblemGemm::TENSOR::B].totalAllocatedBytes(),
                offset,
                stream);
            if(problem.beta())
                newInputs.c = copyRotatingInput(
                    newInputs.c,
                    rotatingPtr,
                    problem.tensors()[ContractionProblemGemm::TENSOR::C].totalAllocatedBytes(),
                    offset,
                    stream);
            newInputs.d = copyRotatingInput(
                newInputs.d,
                rotatingPtr,
                problem.tensors()[ContractionProblemGemm::TENSOR::D].totalAllocatedBytes(),
                offset,
                stream);
            newInputs.e = copyRotatingInput(
                newInputs.e,
                rotatingPtr,
                problem.tensors()[ContractionProblemGemm::TENSOR::E].totalAllocatedBytes(),
                offset,
                stream);
            newInputs.scaleA = copyRotatingInput(
                newInputs.scaleA,
                rotatingPtr,
                problem.tensors()[ContractionProblemGemm::TENSOR::SCALEA].totalAllocatedBytes(),
                offset,
                stream);
            newInputs.scaleB = copyRotatingInput(
                newInputs.scaleB,
                rotatingPtr,
                problem.tensors()[ContractionProblemGemm::TENSOR::SCALEB].totalAllocatedBytes(),
                offset,
                stream);
            newInputs.bias = copyRotatingInput(
                newInputs.bias,
                rotatingPtr,
                problem.tensors()[ContractionProblemGemm::TENSOR::BIAS].totalAllocatedBytes(),
                offset,
                stream);
            newInputs.scaleAlphaVec
                = copyRotatingInput(newInputs.scaleAlphaVec,
                                    rotatingPtr,
                                    problem.tensors()[ContractionProblemGemm::TENSOR::SCALEALPHAVEC]
                                        .totalAllocatedBytes(),
                                    offset,
                                    stream);
            newInputs.metadata = (unsigned char*)copyRotatingInput(
                newInputs.metadata,
                rotatingPtr,
                problem.tensors()[ContractionProblemGemm::TENSOR::METADATA].totalAllocatedBytes(),
                offset,
                stream);
            newInputs.a2aBuf = copyRotatingInput(
                newInputs.a2aBuf,
                rotatingPtr,
                problem.tensors()[ContractionProblemGemm::TENSOR::A2A_BUF].totalAllocatedBytes(),
                offset,
                stream);
            for(auto t : {ContractionProblemGemm::TENSOR::D,
                          ContractionProblemGemm::TENSOR::E,
                          ContractionProblemGemm::TENSOR::BIAS,
                          ContractionProblemGemm::TENSOR::A2A_BUF})
                newInputs.maxElements[t] = problem.tensors()[t].totalAllocatedElements();
            return newInputs;
        }

        std::vector<std::shared_ptr<ProblemInputs>>
            DataInitialization::prepareRotatingGPUOutput(int32_t maxRotatingBufferNum,
                                                         ContractionProblem const*      problem,
                                                         std::shared_ptr<ProblemInputs> inputs,
                                                         hipStream_t                    stream)
        {
            using std::static_pointer_cast;
            std::vector<std::shared_ptr<ProblemInputs>> inputArr;
            inputArr.push_back(inputs);
            if(m_rotatingBuffer == 0)
                return inputArr;

            if(auto gemmProblem = dynamic_cast<ContractionProblemGemm const*>(problem))
            {
                auto    castInputs   = static_pointer_cast<ContractionInputs>(inputs);
                size_t  rotatingSize = getRotatingSize(*gemmProblem, *castInputs);
                int32_t rotatingNum
                    = std::min(maxRotatingBufferNum,
                               static_cast<int32_t>(ceil((float)m_rotatingBuffer / rotatingSize)))
                      - 1; // Minus the original buffer.

                // <= 0 means don't rotating
                rotatingNum = std::max(0, rotatingNum);

                // Mode 1 allocates fixed pools for the run's largest problem. A smaller
                // problem can request more copies than those pools contain.
                if(m_rotatingMode == 1)
                    rotatingNum = std::max(
                        0, std::min(rotatingNum,
                                    static_cast<int32_t>(m_rm->getRotatingMemory().size()) - 1));

                int32_t totalRotatingSizeNeeded = rotatingNum * rotatingSize;
                std::cout << "Rotating buffer set to: " << m_rotatingBuffer
                          << ". Rotating num: " << rotatingNum << ". rotatingSize: " << rotatingSize
                          << std::endl;
                if(m_rotatingMode == 0)
                {
                    auto rotatingAllocatedSize
                        = m_rm->getDataSize() - m_rm->getDataLargestUnitSize();
                    if(totalRotatingSizeNeeded > rotatingAllocatedSize)
                    {
                        std::cout << "Rotating buffer size: " << rotatingAllocatedSize
                                  << " is not enough for rotating buffer size: " << rotatingSize
                                  << " * " << rotatingNum << " = " << totalRotatingSizeNeeded
                                  << std::endl;
                        throw std::runtime_error("Insufficient rotating buffer size.");
                    }
                    uint8_t* ptr = (uint8_t*)m_rm->getData().get() + m_rm->getDataLargestUnitSize();
                    int64_t  offset = 0;
                    for(size_t i = 0; i < rotatingNum; i++)
                    {
                        auto newInputs = createRotatingInput(
                            *gemmProblem, *castInputs, (void*)ptr, offset, stream);
                        inputArr.push_back(static_pointer_cast<ProblemInputs>(
                            std::make_shared<ContractionInputs>(newInputs)));
                    }
                }
                else
                {
                    auto const& mem    = m_rm->getRotatingMemory();
                    int64_t     offset = 0;
                    for(size_t i = 0; i < rotatingNum; i++)
                    {
                        ContractionInputs newInputs = *castInputs;
                        newInputs.a                 = mem[i + 1][0].data.get();
                        newInputs.b                 = mem[i + 1][1].data.get();
                        newInputs.c                 = mem[i + 1][2].data.get();
                        newInputs.d                 = mem[i + 1][3].data.get();
                        newInputs.e                 = mem[i + 1][4].data.get();
                        newInputs.bias              = mem[i + 1][5].data.get();
                        newInputs.scaleAlphaVec     = mem[i + 1][6].data.get();
                        newInputs.metadata          = (unsigned char*)mem[i + 1][7].data.get();
                        inputArr.push_back(static_pointer_cast<ProblemInputs>(
                            std::make_shared<ContractionInputs>(newInputs)));
                    }
                }
            }
            else if(auto groupedProblem
                    = dynamic_cast<ContractionProblemGroupedGemm const*>(problem))
            {
                auto   castInputs   = static_pointer_cast<ContractionGroupedInputs>(inputs);
                size_t rotatingSize = 0;
                for(size_t i = 0; i < castInputs->grouped.size(); i++)
                {
                    rotatingSize
                        += getRotatingSize(groupedProblem->gemms[i], castInputs->grouped[i]);
                }
                int32_t rotatingNum
                    = std::min(maxRotatingBufferNum,
                               static_cast<int32_t>(ceil((float)m_rotatingBuffer / rotatingSize)))
                      - 1; // Minus the original buffer.

                // <= 0 means don't rotating
                rotatingNum = std::max(0, rotatingNum);

                int32_t totalRotatingSizeNeeded = rotatingNum * rotatingSize;
                std::cout << "Rotating buffer set to: " << m_rotatingBuffer
                          << ". Rotating num: " << rotatingNum << ". rotatingSize: " << rotatingSize
                          << std::endl;
                if(m_rotatingMode == 0)
                {
                    auto rotatingAllocatedSize
                        = m_rm->getDataSize() - m_rm->getDataLargestUnitSize();
                    if(totalRotatingSizeNeeded > rotatingAllocatedSize)
                    {
                        std::cout << "Rotating buffer size: " << rotatingAllocatedSize
                                  << " is not enough for rotating buffer size: " << rotatingSize
                                  << " * " << rotatingNum << " = " << totalRotatingSizeNeeded
                                  << std::endl;
                        throw std::runtime_error("Insufficient rotating buffer size.");
                    }
                    uint8_t* ptr = (uint8_t*)m_rm->getData().get() + m_rm->getDataLargestUnitSize();
                    int64_t  offset = 0;
                    for(size_t j = 0; j < rotatingNum; j++)
                    {
                        ContractionGroupedInputs newInputs;
                        newInputs.ws = castInputs->ws;
                        for(size_t i = 0; i < castInputs->grouped.size(); i++)
                        {
                            auto newSingleInput = createRotatingInput(groupedProblem->gemms[i],
                                                                      castInputs->grouped[i],
                                                                      (void*)ptr,
                                                                      offset,
                                                                      stream);
                            newInputs.grouped.push_back(newSingleInput);
                        }
                        inputArr.push_back(static_pointer_cast<ProblemInputs>(
                            std::make_shared<ContractionGroupedInputs>(newInputs)));
                    }
                }
                else
                {
                    ContractionGroupedInputs newInputs;
                    newInputs.ws = castInputs->ws;
                    std::vector<size_t> offsets(ContractionProblemGemm::TENSOR::METADATA, 0);
                    auto const&         mem = m_rm->getRotatingMemory();
                    for(size_t i = 0; i < castInputs->grouped.size(); i++)
                    {
                        auto&             problem        = groupedProblem->gemms[i];
                        ContractionInputs newSingleInput = castInputs->grouped[i];
                        // clang-format off
                        newSingleInput.a             = (void*)((uint8_t*)mem[i + 1][0].data.get() + offsets[0]); offsets[0] += problem.tensors()[ContractionProblemGemm::TENSOR::A].totalAllocatedBytes();
                        newSingleInput.b             = (void*)((uint8_t*)mem[i + 1][1].data.get() + offsets[1]); offsets[1] += problem.tensors()[ContractionProblemGemm::TENSOR::B].totalAllocatedBytes();
                        newSingleInput.c             = (void*)((uint8_t*)mem[i + 1][2].data.get() + offsets[2]); offsets[2] += problem.tensors()[ContractionProblemGemm::TENSOR::C].totalAllocatedBytes();
                        newSingleInput.d             = (void*)((uint8_t*)mem[i + 1][3].data.get() + offsets[3]); offsets[3] += problem.tensors()[ContractionProblemGemm::TENSOR::D].totalAllocatedBytes();
                        newSingleInput.e             = (void*)((uint8_t*)mem[i + 1][4].data.get() + offsets[4]); offsets[4] += problem.tensors()[ContractionProblemGemm::TENSOR::E].totalAllocatedBytes();
                        newSingleInput.bias          = (void*)((uint8_t*)mem[i + 1][5].data.get() + offsets[5]); offsets[5] += problem.tensors()[ContractionProblemGemm::TENSOR::BIAS].totalAllocatedBytes();
                        newSingleInput.scaleAlphaVec = (void*)((uint8_t*)mem[i + 1][6].data.get() + offsets[6]); offsets[6] += problem.tensors()[ContractionProblemGemm::TENSOR::SCALEALPHAVEC].totalAllocatedBytes();
                        newSingleInput.metadata      = (unsigned char*)mem[i + 1][7].data.get() + offsets[7];    offsets[7] += problem.tensors()[ContractionProblemGemm::TENSOR::METADATA].totalAllocatedBytes();
                        // clang-format on
                        newInputs.grouped.push_back(newSingleInput);
                    }
                    inputArr.push_back(static_pointer_cast<ProblemInputs>(
                        std::make_shared<ContractionGroupedInputs>(newInputs)));
                }
            }
            return inputArr;
        }

        DataInitialization::~DataInitialization() {}
    } // namespace Client
} // namespace TensileLite
