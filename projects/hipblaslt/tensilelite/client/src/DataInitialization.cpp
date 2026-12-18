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

#if HIPBLASLT_ENABLE_MXDATAGENERATOR
#include <mxDataGen.hpp>
#include <mxDataGenerator/PreSwizzle.hpp> // preSwizzleScalesGFX950PaddedSize
#include "DataInitializationHelpers.hpp"
#endif
#include "TensorDataManipulation.hpp"
#include "Utility.hpp"
// #include "DataInitializationTyped.hpp"

#include <Tensile/Utils.hpp>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <functional>
#include <iostream>
#include <list>
#include <map>
#include <numeric>
#include <tuple>

namespace TensileLite
{
    namespace Client
    {
        template <typename K, typename T, std::size_t MaxNumEntries = 128>
        class LRUCache
        {
            using Entries    = std::list<K>;
            using EntryTrack = std::pair<T, typename Entries::iterator>;
            using EntryMap   = std::map<K, EntryTrack>;

        public:
            template <typename... Args>
            std::pair<typename EntryMap::iterator, bool> emplace(const K& key, Args&&... args)
            {
                if(!entryMap.count(key))
                {
                    entries.push_back(key);
                    auto&& ret = entryMap.emplace(
                        key, std::make_pair(T(std::forward<Args>(args)...), --entries.end()));
                    while(entries.size() > MaxNumEntries)
                    {
                        auto& front = entries.front();
                        entryMap.erase(front);
                        entries.pop_front();
                    }
                    return ret;
                }
                else
                {
                    auto& track = entryMap.at(key);
                    track.first = T(std::forward<Args>(args)...);
                    entries.splice(entries.end(), entries, track.second);
                }
                return {entryMap.find(key), true};
            }

            size_t count(const K& key) const
            {
                return entryMap.count(key);
            }

            const T& at(const K& key) const
            {
                auto& track = entryMap.at(key);
                entries.splice(entries.end(), entries, track.second);
                return track.first;
            }

            T& at(const K& key)
            {
                auto& track = entryMap.at(key);
                entries.splice(entries.end(), entries, track.second);
                return track.first;
            }

            const K& back() const
            {
                return entries.back();
            }

        private:
            EntryMap entryMap;
            Entries  entries;
        };

        using BitWidth        = uint8_t;
        using Size            = uint64_t;
        // Key includes the tensor index so A and B (which can share dtype+sizes on a square
        // problem) get distinct swizzle entries instead of aliasing each other's data, plus the
        // batch count, batch stride and leading dimension that shape the staged buffer, and the K padding
        // unit (the selected kernel decides it: see swizzledKPadsTo64Bytes).
        using SwizzleCacheKey = std::tuple<size_t, BitWidth, Size, Size, Size, Size, Size, Size>;
        using SwizzleCacheVal = ::Tensor::Manipulation::Tensor;
        using SwizzleCache    = LRUCache<SwizzleCacheKey, SwizzleCacheVal>;
        static thread_local SwizzleCache g_swizzleCache;

        // Each rotating copy starts on a 256-byte boundary.
        static size_t rotatingBytes(size_t bytes)
        {
            return RoundUpToMultiple<size_t>(bytes, 256);
        }

        BitWidth toBitWidth(rocisa::DataType datatype)
        {
            switch(datatype)
            {
            case rocisa::DataType::Double:
                return 64;
            case rocisa::DataType::XFloat32:
            case rocisa::DataType::Float:
                return 32;
            case rocisa::DataType::Half:
            case rocisa::DataType::BFloat16:
                return 16;
            case rocisa::DataType::Int8:
            case rocisa::DataType::Float8_fnuz:
            case rocisa::DataType::BFloat8_fnuz:
            case rocisa::DataType::Float8BFloat8_fnuz:
            case rocisa::DataType::BFloat8Float8_fnuz:
            case rocisa::DataType::Float8:
            case rocisa::DataType::BFloat8:
            case rocisa::DataType::Float8BFloat8:
            case rocisa::DataType::BFloat8Float8:
            case rocisa::DataType::E8:
            case rocisa::DataType::E5M3:
                return 8;
            case rocisa::DataType::Float4:
                return 4;
            default:
                throw std::runtime_error("unsupported datatype");
            }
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
            case InitMode::Maf1_0:
                return "Maf1_0";
            case InitMode::Maf2_0:
                return "Maf2_0";
            case InitMode::Maf2_0UnitScale:
                return "Maf2_0UnitScale";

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
            else if(strValue == ToString(InitMode::Maf1_0))
                mode = InitMode::Maf1_0;
            else if(strValue == ToString(InitMode::Maf2_0))
                mode = InitMode::Maf2_0;
            else if(strValue == ToString(InitMode::Maf2_0UnitScale))
                mode = InitMode::Maf2_0UnitScale;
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

        template <typename T>
        void pruneSparseArray(PruneSparseMode         mode,
                              T*                      array,
                              TensorDescriptor const& tensor,
                              size_t                  pruneDim)
        {
            auto const& sizes        = tensor.sizes();
            auto        count        = CoordCount(sizes.begin(), sizes.end());
            size_t      pruneDimSize = sizes[pruneDim];
            size_t      loop_count   = count / pruneDimSize;
            if(pruneDimSize % 4 != 0)
                throw std::runtime_error("prune dimension size must be multiple of 4.");
            switch(mode)
            {
            case PruneSparseMode::PruneXX00:
            case PruneSparseMode::PruneX0X0:
            case PruneSparseMode::Prune0XX0:
            case PruneSparseMode::PruneX00X:
            case PruneSparseMode::Prune0X0X:
            case PruneSparseMode::Prune00XX:
            case PruneSparseMode::PruneRandom:
                break;
            default:
                throw std::runtime_error("prune mode is not allowed.");
                break;
            }

            constexpr std::array<uint8_t, static_cast<uint32_t>(PruneSparseMode::MaxPruneMode)>
                pruneMask = [] {
                    std::array<uint8_t, static_cast<uint32_t>(PruneSparseMode::MaxPruneMode)> m{};
                    m[static_cast<uint32_t>(PruneSparseMode::PruneXX00)] = 0x3;
                    m[static_cast<uint32_t>(PruneSparseMode::PruneX0X0)] = 0x5;
                    m[static_cast<uint32_t>(PruneSparseMode::Prune0XX0)] = 0x6;
                    m[static_cast<uint32_t>(PruneSparseMode::PruneX00X)] = 0x9;
                    m[static_cast<uint32_t>(PruneSparseMode::Prune0X0X)] = 0xA;
                    m[static_cast<uint32_t>(PruneSparseMode::Prune00XX)] = 0xC;
                    return m;
                }();

#pragma omp parallel
            {
                std::random_device                      rd;
                std::mt19937                            rng(rd());
                std::uniform_int_distribution<uint32_t> dist(
                    1, static_cast<uint32_t>(PruneSparseMode::MaxPruneMode) - 1);

#pragma omp for schedule(static)
                for(size_t loop = 0; loop < loop_count; loop++)
                {
                    std::vector<size_t> coord(tensor.dimensions(), 0);
                    CoordNumberedExclude(
                        loop, coord.begin(), coord.end(), sizes.begin(), sizes.end(), pruneDim);
                    for(size_t pruneDimIdx = 0; pruneDimIdx < pruneDimSize;
                        pruneDimIdx += 4) //traverse along pruneDim
                    {
                        uint32_t umode = static_cast<uint32_t>(mode);
                        if(umode == static_cast<uint32_t>(PruneSparseMode::PruneRandom))
                            umode = dist(rng);

                        uint32_t mask_ = pruneMask[umode];

                        coord[pruneDim] = pruneDimIdx;
                        uint32_t bit    = (mask_) & 0x1u;
                        if(!bit)
                            array[tensor.index(coord)] = T{};

                        coord[pruneDim] = pruneDimIdx + 1;
                        bit             = (mask_ >> 1) & 0x1u;
                        if(!bit)
                            array[tensor.index(coord)] = T{};

                        coord[pruneDim] = pruneDimIdx + 2;
                        bit             = (mask_ >> 2) & 0x1u;
                        if(!bit)
                            array[tensor.index(coord)] = T{};

                        coord[pruneDim] = pruneDimIdx + 3;
                        bit             = (mask_ >> 3) & 0x1u;
                        if(!bit)
                            array[tensor.index(coord)] = T{};
                    }
                }
            }
        }

        template <typename T>
        void compressSparseArray(T*                      dstCompressed,
                                 unsigned char*          dstMeta,
                                 T const*                src,
                                 TensorDescriptor const& tensor,
                                 TensorDescriptor const& tensorC,
                                 TensorDescriptor const& tensorMeta,
                                 size_t                  dim,
                                 bool                    metadataLayout)
        {
            auto const& sizes      = tensor.sizes();
            auto const& sizesC     = tensorC.sizes();
            auto        sizesMeta  = tensorMeta.sizes();
            auto        count      = CoordCount(sizes.begin(), sizes.end());
            size_t      dimSize    = sizes[dim];
            size_t      loop_count = count / dimSize;

            if(dimSize % 4 != 0)
                throw std::runtime_error("compressed dimension size must be multiple of 4.");

            std::memset((void*)dstCompressed, 0, tensorC.totalAllocatedBytes());
            std::memset((void*)dstMeta, 0, tensorMeta.totalAllocatedBytes());

#pragma omp parallel
            {
#pragma omp for schedule(static)
                for(size_t loop = 0; loop < loop_count; loop++)
                {
                    std::vector<size_t> coord(tensor.dimensions());
                    std::vector<size_t> coordC(tensorC.dimensions());
                    std::vector<size_t> coordMeta(tensorMeta.dimensions());
                    std::vector<size_t> _sizesMeta(tensorMeta.dimensions());
                    CoordNumberedExclude(
                        loop, coord.begin(), coord.end(), sizes.begin(), sizes.end(), dim);
                    CoordNumberedExclude(
                        loop, coordC.begin(), coordC.end(), sizesC.begin(), sizesC.end(), dim);
                    //metadata is always a tranpose matrix until we use metadataLayout now.
                    for(int i = 0; i < tensorMeta.dimensions(); i++)
                    {
                        _sizesMeta[i] = sizesMeta[i];
                    }

                    CoordNumberedExclude(loop,
                                         coordMeta.begin(),
                                         coordMeta.end(),
                                         _sizesMeta.begin(),
                                         _sizesMeta.end(),
                                         metadataLayout);
                    coordMeta[metadataLayout] = 0;

                    for(size_t compressDimIdx = 0; compressDimIdx < dimSize;
                        compressDimIdx += 4) //traverse along compressdim
                    {
                        uint32_t metaData = 0;
                        uint32_t metaIdx[2];

                        size_t dstDimCoord = compressDimIdx / 4 * 2;

                        coord[dim]  = compressDimIdx;
                        coordC[dim] = dstDimCoord;

                        T srcData[4];
                        srcData[0] = src[tensor.index(coord)];
                        coord[dim] = compressDimIdx + 1;
                        srcData[1] = src[tensor.index(coord)];
                        coord[dim] = compressDimIdx + 2;
                        srcData[2] = src[tensor.index(coord)];
                        coord[dim] = compressDimIdx + 3;
                        srcData[3] = src[tensor.index(coord)];

                        int nnz = (srcData[0] != T{}) + (srcData[1] != T{}) + (srcData[2] != T{})
                                  + (srcData[3] != T{});
                        if(nnz > 2)
                            throw std::runtime_error("Sparse matrix must contain 2 zero "
                                                     "elements of each 4 elements.");
                        //init metadata = 10
                        metaIdx[0] = 0;
                        metaIdx[1] = 1;

                        if(srcData[2] != T{})
                        {
                            if(srcData[1] != T{})
                            {
                                metaIdx[0] = 1;
                            }
                            metaIdx[1] = 2; //metadata = 20 or 21
                        }
                        if(srcData[3] != T{})
                        {

                            if(srcData[metaIdx[1]] != T{})
                            {
                                metaIdx[0] = metaIdx[1];
                            }
                            metaIdx[1] = 3; //metadata = 32 or 31 or 30
                        }

                        dstCompressed[tensorC.index(coordC)] = srcData[metaIdx[0]];
                        coordC[dim]                          = dstDimCoord + 1;
                        dstCompressed[tensorC.index(coordC)] = srcData[metaIdx[1]];
                        metaData                             = metaIdx[0] | (metaIdx[1] << 2);
                        //meta Data coord
                        size_t shift4bit = (compressDimIdx / 4 % 2) * 4;
                        coordMeta[metadataLayout]     = compressDimIdx / 8;
                        //calculate flatten index of dstMeta
                        size_t flattenIdx = CoordFlattenIndex(
                            coordMeta.begin(), coordMeta.end(), _sizesMeta.begin(), _sizesMeta.end());
                        // store metaData to dstMeta
                        dstMeta[flattenIdx] |= metaData << shift4bit;
                    }
                }
            }
        }

        template <>
        void compressSparseArray<Int8x4>(Int8x4*                 dstCompressed,
                                         unsigned char*          dstMeta,
                                         Int8x4 const*           src,
                                         TensorDescriptor const& tensor,
                                         TensorDescriptor const& tensorC,
                                         TensorDescriptor const& tensorMeta,
                                         size_t                  dim,
                                         bool                    metadataLayout)
        {
            throw std::runtime_error("SparseMatrix doesn't support Int8x4.");
        }

        template <typename T>
        void initCPUSparseInputTemplate(PruneSparseMode         mode,
                                        T*                      dstPruned,
                                        T*                      dstCompressed,
                                        unsigned char*          dstMeta,
                                        TensorDescriptor const& tensor,
                                        TensorDescriptor const& tensorC,
                                        TensorDescriptor const& tensorMeta,
                                        size_t                  dim,
                                        bool                    metadataLayout)
        {
            pruneSparseArray(mode, dstPruned, tensor, dim);
            compressSparseArray(
                dstCompressed, dstMeta, dstPruned, tensor, tensorC, tensorMeta, dim, metadataLayout);
        }

        void initCPUSparseInput(PruneSparseMode         mode,
                                void*                   dstPruned,
                                void*                   dstCompressed,
                                void*                   dstMeta,
                                TensorDescriptor const& tensor,
                                TensorDescriptor const& tensorC,
                                TensorDescriptor const& tensorMeta,
                                size_t                  dim,
                                bool                    metadataLayout)
        {

            //alloc compressed sparse buffer
            switch(tensor.dataType())
            {
            case rocisa::DataType::Half:
                initCPUSparseInputTemplate(mode,
                                           (Half*)(dstPruned),
                                           (Half*)(dstCompressed),
                                           (unsigned char*)(dstMeta),
                                           tensor,
                                           tensorC,
                                           tensorMeta,
                                           dim,
                                           metadataLayout);
                break;
            case rocisa::DataType::BFloat16:
                initCPUSparseInputTemplate(mode,
                                           (BFloat16*)(dstPruned),
                                           (BFloat16*)(dstCompressed),
                                           (unsigned char*)(dstMeta),
                                           tensor,
                                           tensorC,
                                           tensorMeta,
                                           dim,
                                           metadataLayout);
                break;
            case rocisa::DataType::Int8:
                initCPUSparseInputTemplate(mode,
                                           (int8_t*)(dstPruned),
                                           (int8_t*)(dstCompressed),
                                           (unsigned char*)(dstMeta),
                                           tensor,
                                           tensorC,
                                           tensorMeta,
                                           dim,
                                           metadataLayout);
                break;
            case rocisa::DataType::Float8:
                initCPUSparseInputTemplate(mode,
                                           (Float8*)(dstPruned),
                                           (Float8*)(dstCompressed),
                                           (unsigned char*)(dstMeta),
                                           tensor,
                                           tensorC,
                                           tensorMeta,
                                           dim,
                                           metadataLayout);
                break;
            case rocisa::DataType::BFloat8:
                initCPUSparseInputTemplate(mode,
                                           (BFloat8*)(dstPruned),
                                           (BFloat8*)(dstCompressed),
                                           (unsigned char*)(dstMeta),
                                           tensor,
                                           tensorC,
                                           tensorMeta,
                                           dim,
                                           metadataLayout);
                break;
            case rocisa::DataType::Float8_fnuz:
                initCPUSparseInputTemplate(mode,
                                           (Float8_fnuz*)(dstPruned),
                                           (Float8_fnuz*)(dstCompressed),
                                           (unsigned char*)(dstMeta),
                                           tensor,
                                           tensorC,
                                           tensorMeta,
                                           dim,
                                           metadataLayout);
                break;
            case rocisa::DataType::BFloat8_fnuz:
                initCPUSparseInputTemplate(mode,
                                           (BFloat8_fnuz*)(dstPruned),
                                           (BFloat8_fnuz*)(dstCompressed),
                                           (unsigned char*)(dstMeta),
                                           tensor,
                                           tensorC,
                                           tensorMeta,
                                           dim,
                                           metadataLayout);
                break;
            default:
                throw std::runtime_error("SparseMatrix doesn't support");
            }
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
            // First, fill entire buffer with NaN/Inf sentinels from "bad" buffer
            HIP_CHECK_EXC(
                hipMemcpy(dst,
                          bad,
                          multiplyElementSize(totalElements,
                                              DataTypeInfo::Get(descriptor.dataType()).elementSize),
                          kind));
            // Then, copy valid data to middle section, overwriting sentinel padding
            ptrdiff_t dPadding = totalElements - descriptor.totalAllocatedElements();
            dPadding           = multiplyElementSize(dPadding, descriptor.elementBytes());

            // Ensure dPadding/2 is properly aligned for the element type
            // Round dPadding to multiple of (2 * ceil(elementBytes)) to ensure:
            // 1. dPadding is even (so dPadding/2 is a whole number)
            // 2. dPadding/2 is aligned to element boundaries
            float elementBytes = descriptor.elementBytes();
            size_t alignmentBytes = 2 * static_cast<size_t>(std::ceil(std::max(1.0f, elementBytes)));
            dPadding = (dPadding / alignmentBytes) * alignmentBytes;

            void* dstOffset    = (void*)((uint8_t*)dst + dPadding / 2);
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
                   << " but dst=" << dst << " src=" << src
                   << " for tensor " << descriptor.getName();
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

        // Only the 2D A scale has its own gfx950 layout; B and 1D scales never do.
        static bool scaleIsSwizzled2D(MXScaleLayout                 archLayout,
                                      int32_t                       mxScaleFormat,
                                      ContractionProblemGemm const& problem,
                                      int32_t                       tensorIdx)
        {
            if(tensorIdx != ContractionProblemGemm::TENSOR::MXSA)
                return false;
            return detail::selectMXScaleHostLayout(archLayout,
                                                   mxScaleFormat,
                                                   /*isMatrixA=*/true,
                                                   static_cast<int64_t>(problem.mxBlockA()),
                                                   static_cast<int64_t>(problem.mxBlockFreeA()),
                                                   false)
                   == detail::MXScaleHostLayout::Gfx950Swizzled2D;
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
            , m_stridedBatched(args["strided-batched"].as<bool>())
            , m_sparse(args["sparse"].as<int>())
            , m_cEqualsD(args["c-equal-d"].as<bool>() || args["sparse"].as<int>())
            , m_elementsToValidate(args["num-elements-to-validate"].as<int>())
            , m_keepPristineCopyOnGPU(args["pristine-on-gpu"].as<bool>())
            , m_workspaceSize(problemFactory.workspaceSize())
            , m_pruneMode(args["prune-mode"].as<PruneSparseMode>())
            , m_mxScaleFormat(args["mx-scale-format"].as<int>())
            , m_mxDataGenerator(args.count("mx-data-generator")
                                    ? args["mx-data-generator"].as<int>()
                                    : -1)

        {
            {
                HIP_CHECK_EXC(hipGetDevice(&m_deviceId));
#if HIPBLASLT_ENABLE_MXDATAGENERATOR
                hipDeviceProp_t prop;
                HIP_CHECK_EXC(hipGetDeviceProperties(&prop, m_deviceId));
                m_mxScaleLayout = mxScaleLayoutForArchName(prop.gcnArchName);
#endif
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
                        // Sub-byte A/B data (Float4, Float6) must fill whole bytes: the MX packer
                        // writes the last partial byte of a buffer sized in whole bytes, and each
                        // batch must start on a byte. Refuse such a shape here, before any buffer
                        // is sized. Only batch dimensions with more than one entry are stepped.
                        if(i == ContractionProblemGemm::TENSOR::A
                           || i == ContractionProblemGemm::TENSOR::B)
                        {
                            auto const& desc = problem.tensors()[i];
                            bool wholeBytes  = FillsWholeBytes(dataType, numAllocatedElements);
                            for(size_t d = 2; wholeBytes && d < desc.sizes().size(); d++)
                                wholeBytes = desc.sizes()[d] <= 1
                                             || FillsWholeBytes(dataType, desc.strides()[d]);
                            if(!wholeBytes)
                                throw std::runtime_error(
                                    TensileLite::ToString(dataType) + " data "
                                    + (i == ContractionProblemGemm::TENSOR::A ? "A" : "B")
                                    + ": its allocated element count ("
                                    + std::to_string(numAllocatedElements)
                                    + ") and batch strides must fill whole bytes");
                        }

                        if((problem.swizzleTensorA() && i == ContractionProblemGemm::TENSOR::A)
                           || (problem.swizzleTensorB() && i == ContractionProblemGemm::TENSOR::B))
                        {
                            //TODO: support more swizzle types,
                            //      currently, if A then it means MiM = 16, if B then it means MiN = 16
                            size_t MiM_N = 16, MiK = 0, MiKv = 0, PackK = 0;
                            detail::calculateKforSwizzling(dataType, MiK, MiKv, PackK);
                            numAllocatedElements = detail::getSwizzledTensorNumAllocatedElements(
                                problem.tensors()[i], MiM_N, MiK, PackK, /*padTo64Bytes=*/true);
                        }
                        // The swizzled 2D scale is uploaded unpadded, so it keeps the exact
                        // descriptor size.
                        bool const swizzled2DScale
                            = scaleIsSwizzled2D(m_mxScaleLayout, m_mxScaleFormat, problem, i);
                        if(!swizzled2DScale && i == ContractionProblemGemm::TENSOR::MXSA
                           && problem.mxBlockA() != 0)
                        {
                            bool unrollMajor = (problem.freeIndicesA()[0].i != 0);
                            size_t MX = problem.mxBlockA();
                            size_t dimk = 128 / MX;
                            numAllocatedElements = getSwizzledMXTensorNumAllocatedElements(problem.tensors()[i], dimk, unrollMajor);
                        }
                        else if(!swizzled2DScale && i == ContractionProblemGemm::TENSOR::MXSB
                                && problem.mxBlockB() != 0)
                        {
                            bool unrollMajor = (problem.freeIndicesB()[0].i != 0);
                            size_t MX = problem.mxBlockB();
                            size_t dimk = 128 / MX;
                            numAllocatedElements = getSwizzledMXTensorNumAllocatedElements(problem.tensors()[i], dimk, unrollMajor);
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
                // init-scaleA/B have no CLI default. A scale whose init was not given is 2, or
                // 0.5 (Maf1_0) when its operand is Maf1_0: MAF1.0 scales A and B by 0.5 each, as
                // hipBLASLt's maf1_0 does. An explicit init-scaleA/B always wins.
                if(!args.count(initName)
                   && (i == ContractionProblemGemm::TENSOR::SCALEA
                       || i == ContractionProblemGemm::TENSOR::SCALEB))
                {
                    char const* operand
                        = i == ContractionProblemGemm::TENSOR::SCALEA ? "init-a" : "init-b";
                    m_vdata[i].init
                        = args.count(operand) && args[operand].as<InitMode>() == InitMode::Maf1_0
                              ? InitMode::Maf1_0
                              : InitMode::Two;
                }
                // init-mx-a/b have no CLI default either. An MX scale whose init was not given
                // is 1, or its operand's mode when that is a MAF mode: MAF data prescribes its
                // own block scales, and an equal data and scale init is what the MX generator
                // treats as "no separate scale init". An explicit init-mx-a/b always wins.
                if(!args.count(initName)
                   && (i == ContractionProblemGemm::TENSOR::MXSA
                       || i == ContractionProblemGemm::TENSOR::MXSB))
                {
                    char const* operand
                        = i == ContractionProblemGemm::TENSOR::MXSA ? "init-a" : "init-b";
                    m_vdata[i].init = args.count(operand) && IsMaf(args[operand].as<InitMode>())
                                          ? args[operand].as<InitMode>()
                                          : InitMode::One;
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
                            auto  it      = m_vdata[i].pristine.find(dataType);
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
                            m_rm          = std::make_shared<RotatingMemory>(vec_rm.size());
                            isRMInitPost = true;
                        }
                        m_rm->addRotatingSize(getCopySizes(problem));
                        m_rm->raiseOriginalSizes(vec_rm);
                    }
                    else if(auto ptr = dynamic_cast<ContractionProblemGroupedGemm const*>(p.get()))
                    {
                        const ContractionProblemGroupedGemm& grouped = *ptr;
                        std::vector<size_t>                    vec_rm;
                        for(auto const& problem : grouped.gemms)
                        {
                            std::vector<size_t> tmp_rm;
                            for(size_t i = 0; i < problem.tensors().size(); i++)
                            {
                                if(i > ContractionProblemGemm::TENSOR::METADATA
                                   && i != ContractionProblemGemm::TENSOR::A2A_BUF)
                                    continue;
                                auto dataType = problem.tensors()[i].dataType();
                                auto  it      = m_vdata[i].pristine.find(dataType);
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
                                size_t const bytes = multiplyElementSize(
                                    it->second.maxElements, DataTypeInfo::Get(dataType).elementSize);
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
                            m_rm          = std::make_shared<RotatingMemory>(vec_rm.size());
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
                        value = getValueWithUpperLowerBoundFP<double>(2.0, -2.0);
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
                std::cout << "MX data generator: on, A/B come from mxDataGenerator for MX and "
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

            // Force problem-dependent initialization for MX FP4 to enable mxDataGenerator
            if(args.count("mx-a-block") && args["mx-a-block"].as<int>() > 0)
                m_problemDependentData = true;
            if(args.count("mx-b-block") && args["mx-b-block"].as<int>() > 0)
                m_problemDependentData = true;
            if(m_mxDataGenerator == 1)
                m_problemDependentData = true;

            allocNewCPUInputs();
            allocNewGPUInputs();

            for(auto& it : m_vdata)
            {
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
                                  &it - m_vdata.data());
                        HIP_CHECK_EXC(
                            hipMemcpy(pUnit.gpuInput.valid.get(),
                                      pUnit.cpuInput.valid.get(),
                                      multiplyElementSize(pUnit.maxElements, dataTypeSize),
                                      hipMemcpyHostToDevice));
                        pUnit.gpuValidEpoch    = m_inputEpoch;
                        pUnit.gpuValidElements = pUnit.maxElements;
                    }
                    // Init and copy bad from cpu to gpu
                    if(pUnit.gpuInput.bad && pUnit.cpuInput.bad)
                    {
                        initArray(p.first,
                                  InitMode::BadOutput,
                                  pUnit.cpuInput.bad.get(),
                                  pUnit.maxElements);
                        HIP_CHECK_EXC(
                            hipMemcpy(pUnit.gpuInput.bad.get(),
                                      pUnit.cpuInput.bad.get(),
                                      multiplyElementSize(pUnit.maxElements, dataTypeSize),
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
                    ss << "[" << tensorIdx << "]" << "Failed to allocate gpu input " << it.name
                       << " type(" << DataTypeInfo::Get(p.first).abbrev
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

            // Grouped GEMM fills block-scaled (MX) sides through initArray, not mxDataGenerator, so a
            // MAF mode would reach neither the data nor the block scales (MX FP4 data fails on the
            // type, and the scales keep init-mx-a/-b). Refuse it instead of running something else.
            for(auto const& gemm : problem.gemms)
            {
                struct Side
                {
                    char const* name;
                    bool        mx;
                    int         data, scale;
                };
                for(Side const side : {Side{"A",
                                            isMXTensor(gemm.a(), gemm.mxBlockA()),
                                            ContractionProblemGemm::TENSOR::A,
                                            ContractionProblemGemm::TENSOR::MXSA},
                                       Side{"B",
                                            isMXTensor(gemm.b(), gemm.mxBlockB()),
                                            ContractionProblemGemm::TENSOR::B,
                                            ContractionProblemGemm::TENSOR::MXSB}})
                    for(int tensor : {side.data, side.scale})
                        if(side.mx && IsMaf(m_vdata[tensor].init))
                            throw std::runtime_error(ToString(m_vdata[tensor].init)
                                                     + " block-scaled (MX) data is not supported "
                                                       "for grouped GEMM ("
                                                     + side.name + " side)");
            }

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
                                          i);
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
            // Always drive mxDataGenerator for MX sides so data and scales stay
            // coordinated. initializeMXData also produces the arch-appropriate
            // swizzled scale into gpuInput.valid (when m_mxScaleLayout selects
            // one), so copySwizzledToGPUBuffer just forwards it; otherwise the
            // canonical scale (cpuInput.valid) is uploaded via the normal path.
            bool useMXGenerator = isMXProblem(problem);
            if(useMXGenerator)
                initializeMXData(problem);

            // A MAF mode keeps its own non-block-scaled data, so its side stays on initArray.
            bool const generateNonMXAB = !useMXGenerator && m_mxDataGenerator == 1;
            bool const generateNonMXA
                = generateNonMXAB && !IsMaf(m_vdata[ContractionProblemGemm::TENSOR::A].init);
            bool const generateNonMXB
                = generateNonMXAB && !IsMaf(m_vdata[ContractionProblemGemm::TENSOR::B].init);
            if((generateNonMXA || generateNonMXB) && problem.sparse())
                throw std::runtime_error("mx-data-generator=1 does not support sparse problems");
            if(generateNonMXA)
                initNonMXSideWithMXGenerator(ContractionProblemGemm::TENSOR::A,
                                             ContractionProblemGemm::TENSOR::MXSA,
                                             problem.a(),
                                             problem.transA(),
                                             /*isMatrixA=*/true);
            if(generateNonMXB)
                initNonMXSideWithMXGenerator(ContractionProblemGemm::TENSOR::B,
                                             ContractionProblemGemm::TENSOR::MXSB,
                                             problem.b(),
                                             problem.transB(),
                                             /*isMatrixA=*/false);

            auto& tensors = problem.tensors();
            for(size_t i = 0; i < m_vdata.size(); i++)
            {
                if(i == ContractionProblemGemm::TENSOR::COMPRESSED
                   or i == ContractionProblemGemm::TENSOR::METADATA)
                    continue;

                if(useMXGenerator && (i == ContractionProblemGemm::TENSOR::A
                                      || i == ContractionProblemGemm::TENSOR::B
                                      || i == ContractionProblemGemm::TENSOR::MXSA
                                      || i == ContractionProblemGemm::TENSOR::MXSB))
                    continue;

                if((generateNonMXA && i == ContractionProblemGemm::TENSOR::A)
                   || (generateNonMXB && i == ContractionProblemGemm::TENSOR::B))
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
                            initProblemTensor(problem,
                                              p.first,
                                              m_vdata[i].init,
                                              p.second.cpuInput.valid.get(),
                                              i);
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

        void DataInitialization::initProblemTensor(ContractionProblemGemm const& problem,
                                                   rocisa::DataType              dataType,
                                                   InitMode                      initMode,
                                                   void*                         array,
                                                   size_t                        i)
        {
            TensorDescriptor const& tensor = problem.tensors()[i];
            bool const              perBatch
                = (initMode == InitMode::Maf2_0 || initMode == InitMode::Maf2_0UnitScale)
                  && problem.batchMode() == ContractionProblemGemm::BATCHMODE::POINTER_ARRAY
                  && i <= ContractionProblemGemm::TENSOR::C && problem.batchIndices().size() == 1;
            if(!perBatch)
            {
                initArray(dataType, initMode, array, tensor, i);
                return;
            }
            // hipBLASLt fills each pointer-array batch as its own matrix of M + ld * (N - 1)
            // elements, seeded i + 3 * batch. A broadcast batch (stride 0) is one matrix and keeps
            // batch 0's data; overlapping batches are filled in order, so the last one wins.
            auto const&  batch   = problem.batchIndices()[0];
            size_t const dim     = i == ContractionProblemGemm::TENSOR::A   ? batch.a
                                   : i == ContractionProblemGemm::TENSOR::B ? batch.b
                                                                            : batch.c;
            auto         sizes   = tensor.sizes();
            auto const&  strides = tensor.strides();
            size_t const batches = strides[dim] == 0 ? 1 : sizes[dim];
            size_t const stride
                = multiplyElementSize(strides[dim], DataTypeInfo::Get(dataType).elementSize);
            sizes[dim] = 1;
            TensorDescriptor const slice(tensor.getName().c_str(),
                                         tensor.dataType(),
                                         sizes.begin(),
                                         sizes.end(),
                                         strides.begin(),
                                         strides.end());
            for(size_t b = 0; b < batches; b++)
                initArray(dataType,
                          initMode,
                          static_cast<uint8_t*>(array) + b * stride,
                          slice,
                          i + 3 * b);
        }

#if HIPBLASLT_ENABLE_MXDATAGENERATOR

        using namespace detail;

        static std::string_view initModeToMXMethod(InitMode mode)
        {
            switch(mode)
            {
            case InitMode::Zero:
                return "Zeros";
            case InitMode::One:
                return "Ones";
            case InitMode::Two:
                return "Twos";
            case InitMode::NegOne:
                return "NegOnes";
            case InitMode::Max:
                return "MaxVals";
            case InitMode::DenormMin:
                return "DenormMins";
            case InitMode::DenormMax:
                return "DenormMaxs";
            // BadInput/BadOutput alias to NaN/Inf in tensilelite.
            case InitMode::NaN:
            case InitMode::BadInput:
                return "NaNs";
            case InitMode::Inf:
            case InitMode::BadOutput:
                return "Infs";
            case InitMode::Identity:
                return "Identity";
            case InitMode::SerialIdx:
            case InitMode::SerialDim0:
            case InitMode::SerialDim1:
                return "Sequential";
            // mxDataGenerator has a single trig family, so all sin/cos/abs/ind
            // variants collapse to the same string.
            case InitMode::TrigSin:
            case InitMode::TrigCos:
            case InitMode::TrigAbsSin:
            case InitMode::TrigAbsCos:
            case InitMode::TrigIndSin:
            case InitMode::TrigIndCos:
            case InitMode::TrigIndAbsSin:
            case InitMode::TrigIndAbsCos:
                return "TrigonometricFromFloat";
            // Random maps to rand_int (per-dtype integer range) so low-precision
            // MX validation stays exact, matching the legacy integer init.
            case InitMode::Random:
                return "rand_int";
            // RandomNarrow/RandomNegPosLimited map to Bounded[-1,1] (the window
            // generateMXInput is already pinned to).
            case InitMode::RandomNarrow:
            case InitMode::RandomNegPosLimited:
                return "Bounded";
            // UniformLowPrecision routes to mxDataGenerator's Bounded with the
            // hard-coded [-6, 6] window (full FP4 E2M1 range) inside
            // generateMXInput. No UE8M0/scaleType guard is applied here;
            // generateMXInput's "uniform_low_precision" arm intentionally has
            // none because the [-6, 6] data range fits well inside UE8M0's
            // exponent range.
            case InitMode::UniformLowPrecision:
                return "uniform_low_precision";
            // MAF1.0 block-scaled data (mxDataGenerator Maf1_0): every block scale 0.5, data
            // codes = sin (A) / cos (B) of the logical index, rounded at unit scale.
            case InitMode::Maf1_0:
                return "maf1_0";
            // Maf2_0 block-scaled data (mxDataGenerator Maf2_0): E8M0 binomial power-of-two
            // scales, FP4 with E4M3/E5M3 scales N(0.34375, 0.08); data uniform over the finite
            // encodings.
            case InitMode::Maf2_0:
                return "maf2_0";
            // MAF2.0 X=1 rows (MX FP8, FP4): unit block scales, N(0,1) data.
            case InitMode::Maf2_0UnitScale:
                return "maf2_0_unit_scale";
            // Free / Count have no mxDataGenerator analogue; throw rather than
            // silently fall through to an unrelated distribution.
            case InitMode::Free:
            case InitMode::Count:
                break;
            }
            throw std::runtime_error(
                "initModeToMXMethod: InitMode '" + ToString(mode)
                + "' has no mxDataGenerator mapping; either pick a supported "
                  "InitMode (Zero, One, Two, NegOne, Max, DenormMin, DenormMax, "
                  "NaN, Inf, BadInput, BadOutput, Identity, SerialIdx/Dim0/Dim1, "
                  "Trig{Sin,Cos,AbsSin,AbsCos}[Ind], Random, RandomNarrow, "
                  "RandomNegPosLimited, UniformLowPrecision, Maf1_0, Maf2_0, "
                  "Maf2_0UnitScale) "
                  "or add a mapping in initModeToMXMethod.");
        }

        static bool isConstantScaleInitMode(InitMode mode)
        {
            switch(mode)
            {
            case InitMode::Zero:
            case InitMode::One:
            case InitMode::Two:
            case InitMode::Max:
            case InitMode::NaN:
            case InitMode::Inf:
            case InitMode::BadInput:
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
            return IsRandomLike(dataInit) && isConstantScaleInitMode(scaleInit);
        }

        // generateMXInput emits scales packed for the unpadded data K, but setMXScaleA/B
        // pad ceil(K/mxBlock) up to a multiple of 8. When those differ (e.g. K=384 →
        // 12 padded to 16) the kernel and CPU reference read every (m>0, k_block) at the
        // wrong byte. Only the K-fast layouts (bound dim at index 0 → TN A / NT B) need
        // this: K-slow layouts keep K-blocks as the slow axis and the unfilled padding
        // tail is already zero from the pre-memset. Walk the free axis backward so the
        // expansion can happen in place.
        static void restrideMXScaleBufferKFast(uint8_t* buffer,
                                               size_t   compactFreeDim,
                                               size_t   compactKBlocks,
                                               size_t   paddedKBlocks,
                                               size_t   elemBytes)
        {
            if(compactKBlocks == paddedKBlocks || compactFreeDim == 0)
                return;
            const size_t compactRow = compactKBlocks * elemBytes;
            const size_t paddedRow  = paddedKBlocks * elemBytes;
            const size_t padTail    = paddedRow - compactRow;
            for(size_t f = compactFreeDim; f-- > 1;)
            {
                std::memmove(buffer + f * paddedRow, buffer + f * compactRow, compactRow);
                std::memset(buffer + f * paddedRow + compactRow, 0x00, padTail);
            }
            std::memset(buffer + compactRow, 0x00, padTail);
        }

        void DataInitialization::initializeMXData(ContractionProblemGemm const& problem)
        {
            // Seeds A, B, MXSA, MXSB so the default-init loop in initializeCPUInputs
            // can skip them. MX sides go through mxDataGenerator (data + scales
            // generated together); non-MX sides (mixed-mode A=MX, B=BF16) fall back
            // to the default initArray path so buffers don't stay uninitialised.
            auto const& tensors = problem.tensors();
            bool const  abFromInitArray = (m_mxDataGenerator == 0);

            auto initTensorFromDefault = [&](int i) {
                for(auto& p : m_vdata[i].pristine)
                {
                    if(p.second.initDescriptor[0] != tensors[i])
                    {
                        p.second.initDescriptor[0] = tensors[i];
                        initProblemTensor(
                            problem, p.first, m_vdata[i].init, p.second.cpuInput.valid.get(), i);
                        ++m_inputEpoch; // host input rewritten
                    }
                }
            };

            // Reset preswizzle flags; they will be set below if gpuInput.valid is populated.
            m_mxPreswizzledA = false;
            m_mxPreswizzledB = false;

            // The gfx950 1xK pre-swizzle depends on the solution's MFMA K and on the
            // scale tensor being a whole number of 32 x 256 tiles.
            auto gfx950PreswizzleApplies = [&](TensorDescriptor const& scaleDesc,
                                               size_t                  mxBlock,
                                               size_t                  boundIdx) {
                if(m_currentSolution == nullptr || mxBlock == 0)
                    return false;
                int32_t const    miK           = m_currentSolution->sizeMapping.matrixInstruction[2];
                constexpr size_t swizzleTileMN = 32; // 2 SIMDs * 16 lanes per wave for MN access
                constexpr size_t tileK         = 256 / swizzleTileMN; // scale blocks per wave in K
                if(miK <= 0 || miK % mxBlock != 0)
                    return false;
                // The scale tensor is [K blocks, MN] for a K-contiguous operand and
                // the transpose of that for a free-dim contiguous one.
                std::vector<size_t> const& sizes = scaleDesc.sizes();
                return sizes[boundIdx] % tileK == 0
                       && sizes[boundIdx == 0 ? 1 : 0] % swizzleTileMN == 0;
            };

            detail::MXScaleHostLayout const layoutA = detail::selectMXScaleHostLayout(
                m_mxScaleLayout,
                m_mxScaleFormat,
                /*isMatrixA=*/true,
                static_cast<int64_t>(problem.mxBlockA()),
                static_cast<int64_t>(problem.mxBlockFreeA()),
                gfx950PreswizzleApplies(
                    problem.mxsa(), problem.mxBlockA(), problem.boundIndices()[0].a));
            detail::MXScaleHostLayout const layoutB = detail::selectMXScaleHostLayout(
                m_mxScaleLayout,
                m_mxScaleFormat,
                /*isMatrixA=*/false,
                static_cast<int64_t>(problem.mxBlockB()),
                static_cast<int64_t>(problem.mxBlockFreeB()),
                gfx950PreswizzleApplies(
                    problem.mxsb(), problem.mxBlockB(), problem.boundIndices()[0].b));

            // We pass cpuInput.valid (host) pointers because the CPU reference
            // path needs those bytes host-side anyway.
            auto initOneMXSide
                = [&](int                     dataTensorEnum,
                      int                     scaleTensorEnum,
                      TensorDescriptor const& dataDesc,
                      TensorDescriptor const& scaleDesc,
                      size_t                  mxBlock,
                      rocisa::DataType        scaleEltType,
                      bool                    transposed,
                      bool                    isMatrixA,
                      detail::MXScaleHostLayout hostLayout,
                      bool*                   preswizzledFlag) {
                  MXScaleLayout const swizzleLayout = detail::mxSwizzleOf(hostLayout);
                  bool const          swizzled2D
                      = hostLayout == detail::MXScaleHostLayout::Gfx950Swizzled2D;
                  size_t const boundIdx = isMatrixA ? problem.boundIndices()[0].a
                                                    : problem.boundIndices()[0].b;
                  bool const kFast    = (boundIdx == 0);

                  // The K-slow 2D downsample writes a free stride that the swizzled
                  // layout does not define.
                  if(swizzled2D && !kFast)
                      throw std::runtime_error(
                          "2D MX scale on gfx950 supports only K-contiguous (TN) operands");

                  // Maf1_0 and Maf2_0 MX data come from mxDataGenerator; Maf2_0UnitScale is the
                  // FP8 and FP4 plan.
                  auto const dataInit = m_vdata[dataTensorEnum].init;
                  if(dataInit == InitMode::Maf1_0 && abFromInitArray)
                      throw std::runtime_error(
                          "Maf1_0 block-scaled (MX) data needs mx-data-generator=1");
                  if((dataInit == InitMode::Maf2_0 || dataInit == InitMode::Maf2_0UnitScale)
                     && abFromInitArray)
                      throw std::runtime_error(
                          "Maf2_0 block-scaled (MX) data needs mx-data-generator=1");
                  // The MAF block scales come from mxDataGenerator too; initArray would fill
                  // them with sin(idx) or N(0, 1), negative values included.
                  auto const scaleInit = m_vdata[scaleTensorEnum].init;
                  if(IsMaf(scaleInit) && abFromInitArray)
                      throw std::runtime_error(ToString(scaleInit)
                                               + " block scales (MX) need mx-data-generator=1");
                  if(dataInit == InitMode::Maf2_0UnitScale
                     && dataDesc.dataType() != rocisa::DataType::Float4
                     && dataDesc.dataType() != rocisa::DataType::Float8
                     && dataDesc.dataType() != rocisa::DataType::BFloat8)
                      throw std::runtime_error("Maf2_0UnitScale applies to block-scaled Float8, "
                                               "BFloat8 and Float4 data only; use Maf2_0");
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

                  bool const kIsRows = (isMatrixA && transposed) || (!isMatrixA && !transposed);

                  // maf2_0 seeds each matrix and batch apart, as hipBLASLt does: abc + 3 * batch.
                  // maf1_0 takes sin (A) or cos (B) and the batch's index offset from it. A
                  // zero batch stride broadcasts one matrix, so every batch regenerates batch 0
                  // and the shared data matches each batch's scales and the reference.
                  bool const broadcastBatch
                      = dataDesc.sizes().size() > 2 && dataDesc.strides()[2] == 0;
                  auto maf2_0SeedIndex = [isMatrixA, broadcastBatch](size_t b) {
                      return static_cast<uint32_t>((isMatrixA ? 0 : 1)
                                                   + 3 * (broadcastBatch ? 0 : b));
                  };

                  auto& pristineData = m_vdata[dataTensorEnum].pristine[dataDesc.dataType()];
                  auto& pristineScale = m_vdata[scaleTensorEnum].pristine[scaleEltType];

                  // prepareGPUInputs() runs once per solution, so without this
                  // the generator re-runs for every solution on identical input.
                  // Same idea as the non-MX initDescriptor check below.
                  
                  bool const descriptorsUnchanged
                      = pristineData.initDescriptor.size() == 1
                        && pristineScale.initDescriptor.size() == 1
                        && pristineData.initDescriptor[0] == dataDesc
                        && pristineScale.initDescriptor[0] == scaleDesc;

                  // gfx1250 swizzles depend only on the tensor descriptors, so an
                  // unchanged descriptor means both the canonical scale and the cached
                  // swizzled bytes are still valid. gfx950 is excluded because its
                  // preswizzle choice also depends on the current solution's MI shape.
                  if(m_mxScaleLayout == MXScaleLayout::GFX1250 && descriptorsUnchanged)
                  {
                      sideOutcome.name = "pre_solution_mx_side_cache_hit";
                      return;
                  }

                  auto const cachedSwizzled = m_mxSwizzledDescriptor.find(scaleTensorEnum);
                  bool const hasMatchingSwizzledScale
                      = hostLayout != detail::MXScaleHostLayout::Canonical
                        && cachedSwizzled != m_mxSwizzledDescriptor.end()
                        && cachedSwizzled->second == scaleDesc;

                  // A canonical-only upload means gpuInput.valid no longer holds a
                  // trustworthy swizzled scale for this tensor, so clear the cache tag
                  // before any later reuse decision observes stale metadata.
                  if(hostLayout == detail::MXScaleHostLayout::Canonical)
                      m_mxSwizzledDescriptor.erase(scaleTensorEnum);

                  // gfx950 can skip regeneration only when the descriptor is unchanged
                  // and any required preswizzled copy is already known to match this
                  // scale descriptor. When that cache hit happens, remember that
                  // gpuInput.valid already contains the solution-ready layout.
                  if(m_mxScaleLayout == MXScaleLayout::GFX950 && descriptorsUnchanged
                     && (hostLayout == detail::MXScaleHostLayout::Canonical
                         || hasMatchingSwizzledScale))
                  {
                      if(hasMatchingSwizzledScale)
                          *preswizzledFlag = true;
                      sideOutcome.name = "pre_solution_mx_side_cache_hit";
                      return;
                  }

                  // A swizzle cache miss need not change the canonical host inputs.
                  sideOutcome.name = descriptorsUnchanged ? "pre_solution_mx_side_swizzle_rebuild"
                                                          : "pre_solution_mx_side_host_regenerate";

                  if(pristineData.initDescriptor.size() == 1)
                      pristineData.initDescriptor[0] = dataDesc;
                  if(pristineScale.initDescriptor.size() == 1)
                      pristineScale.initDescriptor[0] = scaleDesc;

                  // Element-size-aware byte stride: FP4 (0.5), FP6 (0.75), FP8 (1.0).
                  size_t dataBatchStrideBytes  = 0;
                  size_t scaleBatchStrideBytes = 0;
                  if(batchCount > 1)
                  {
                      dataBatchStrideBytes
                          = multiplyElementSize(dataDesc.strides()[2], dataDesc.elementBytes());
                      scaleBatchStrideBytes = scaleDesc.strides()[scaleDesc.sizes().size() - 1];
                  }

                  auto dataInitMode  = m_vdata[dataTensorEnum].init;
                  auto scaleInitMode = m_vdata[scaleTensorEnum].init;

                  hipDataType const hipDataT = hipMxDataTypeForDataGenerator(dataDesc.dataType());
                  hipDataType const hipScaleT = hipMxScaleTypeForDataGenerator(scaleEltType);

                  // cpuInput.valid always holds the canonical (non-swizzled) scale.
                  // generateMXInput emits scales packed for the unpadded data K, but
                  // setMXScaleA/B pad ceil(K/mxBlock) up to a multiple of 8. For K-fast
                  // layouts (bound dim at index 0) the compact and padded K-block counts
                  // can differ, so we must restride the canonical buffer in place so the
                  // kernel and CPU reference read every (free, k_block) at the right byte
                  // (develop #7683). K-slow layouts keep K as the slow axis, so padded
                  // K blocks fall in the pre-memset zero tail, but gfx950 also pads the
                  // free dimension to a multiple of 32, and each K block's row of scales
                  // is restrided to that padded length.
                  auto const  freeIdx  = isMatrixA ? problem.freeIndicesA()[0].i
                                                   : problem.freeIndicesB()[0].i;
                  size_t const compactKBlocks
                      = (dataDesc.sizes()[boundIdx] + mxBlock - 1) / mxBlock;
                  size_t const paddedKBlocks = scaleDesc.sizes()[boundIdx];
                  size_t const compactFree   = dataDesc.sizes()[freeIdx];
                  size_t const scaleElemSize = DataTypeInfo::Get(scaleDesc.dataType()).elementSize;
                  // K-slow layouts store one row of free-dimension scales per K block, and
                  // gfx950 pads that row to a multiple of 32: rows of the compact
                  // [K block][free] scales generateMXInput emits move to this stride.
                  size_t const paddedFree = kFast ? 0 : scaleDesc.strides()[boundIdx];
                  // Bytes generateMXInput emits per batch, before K-block padding: one
                  // scale per free element and K block, a partial trailing block included.
                  size_t const naturalBytes = compactFree * compactKBlocks * scaleElemSize;

                  // Free-dim extent of one scaling tile. At 1 tiledFree ==
                  // compactFree and no staging buffer is allocated, so this
                  // collapses to the original code path.
                  size_t const mxBlockFree = std::max<size_t>(
                      1, isMatrixA ? problem.mxBlockFreeA() : problem.mxBlockFreeB());
                  size_t const tiledFree = (compactFree + mxBlockFree - 1) / mxBlockFree;
                  bool const   unsignedExponentScale
                      = (scaleDesc.dataType() == rocisa::DataType::E8);

                  // generateMXInput always emits one scale per (free element,
                  // K-block), which is larger than the tiled scale tensor, so it
                  // cannot write straight into scalePtr.
                  std::vector<uint8_t> mxFreeStaging;
                  if(mxBlockFree > 1 && !descriptorsUnchanged)
                      mxFreeStaging.assign(compactFree * compactKBlocks * scaleElemSize, 0x00);

                  if(abFromInitArray && mxBlockFree > 1 && !swizzled2D)
                      throw std::runtime_error(
                          "mx-data-generator=0 is not supported with MXBlockFree > 1");

                  // With unchanged descriptors (a later solution needing a swizzle the
                  // cached copy does not have), the data and canonical scale are
                  // already in cpuInput.valid.
                  if(!descriptorsUnchanged && abFromInitArray)
                  {
                      ++m_inputEpoch; // canonical host data and scale rewritten
                      std::memset(pristineScale.cpuInput.valid.get(),
                                  0x00,
                                  scaleDesc.totalAllocatedBytes());
                      initArray(dataDesc.dataType(),
                                dataInitMode,
                                pristineData.cpuInput.valid.get(),
                                dataDesc);

                      // Scales follow init-mx-a/b, but only the entries generateMXInput
                      // would emit are kept so the K-block padding stays zero exactly as
                      // in the generated layout.
                      // A 2D scale tensor has one row per free tile, not per free element.
                      size_t const initNaturalBytes
                          = swizzled2D ? tiledFree * compactKBlocks * scaleElemSize : naturalBytes;
                      std::vector<uint8_t> initScale(scaleDesc.totalAllocatedBytes());
                      initArray(scaleDesc.dataType(), scaleInitMode, initScale.data(), scaleDesc);
                      for(size_t b = 0; b < batchCount; b++)
                      {
                          auto const natural = naturalMXScaleFromCanonical(
                              initScale.data() + b * scaleBatchStrideBytes,
                              initNaturalBytes,
                              kFast,
                              tiledFree,
                              compactKBlocks,
                              paddedKBlocks,
                              scaleElemSize,
                              paddedFree);
                          auto* scalePtr = static_cast<uint8_t*>(pristineScale.cpuInput.valid.get())
                                           + b * scaleBatchStrideBytes;
                          std::memcpy(scalePtr, natural.data(), initNaturalBytes);
                          if(kFast)
                              restrideMXScaleBufferKFast(
                                  scalePtr, tiledFree, compactKBlocks, paddedKBlocks, scaleElemSize);
                          else
                              restrideMXScaleBufferKFast(
                                  scalePtr, compactKBlocks, compactFree, paddedFree, scaleElemSize);
                      }
                  }
                  else if(!descriptorsUnchanged)
                  {
                      ++m_inputEpoch; // canonical host data and scale rewritten
                      std::memset(pristineScale.cpuInput.valid.get(),
                                  0x00,
                                  scaleDesc.totalAllocatedBytes());
                      for(size_t b = 0; b < batchCount; b++)
                      {
                          auto* dataPtr = static_cast<uint8_t*>(pristineData.cpuInput.valid.get())
                                          + b * dataBatchStrideBytes;
                          auto* scalePtr = static_cast<uint8_t*>(pristineScale.cpuInput.valid.get())
                                           + b * scaleBatchStrideBytes;
                          auto* genScalePtr = (mxBlockFree > 1) ? mxFreeStaging.data() : scalePtr;
                          generateMXInput(hipDataT,
                                          hipScaleT,
                                          dataPtr,
                                          genScalePtr,
                                          rows,
                                          cols,
                                          stride,
                                          transposed,
                                          isMatrixA ? mxBlock : 1,
                                          isMatrixA ? 1 : mxBlock,
                                          isMatrixA,
                                          MXScaleLayout::None,
                                          initModeToMXMethod(dataInitMode),
                                          -1.0f,
                                          1.0f,
                                          initModeToMXMethod(scaleInitMode),
                                          maf2_0SeedIndex(b),
                                          /*returnReference=*/false);
                          // Collapse the free dimension before restriding: restride
                          // fixes K-block padding, which is the orthogonal axis.
                          if(mxBlockFree > 1)
                              downsampleMXScaleFreeDim(scalePtr,
                                                       genScalePtr,
                                                       compactFree,
                                                       compactKBlocks,
                                                       mxBlockFree,
                                                       scaleElemSize,
                                                       kFast,
                                                       takeMXScaleTileMax(dataInitMode,
                                                                          unsignedExponentScale));
                          // Rows that took a larger tile scale keep their generated value.
                          // FP4 and FP6 data are not re-quantized.
                          bool const fp8Data = dataDesc.dataType() == rocisa::DataType::Float8
                                               || dataDesc.dataType() == rocisa::DataType::BFloat8;
                          if(mxBlockFree > 1 && fp8Data
                             && takeMXScaleTileMax(dataInitMode, unsignedExponentScale))
                              detail::requantizeMXFp8ToTileScales(
                                  dataPtr,
                                  stride,
                                  genScalePtr,
                                  scalePtr,
                                  compactFree,
                                  dataDesc.sizes()[boundIdx],
                                  mxBlock,
                                  mxBlockFree,
                                  kFast,
                                  dataDesc.dataType() == rocisa::DataType::Float8
                                      ? detail::MXFp8Kind::E4M3
                                      : detail::MXFp8Kind::E5M2);
                          if(shouldVaryMXScaleFreeTiles(
                                 dataInitMode, scaleInitMode, mxBlockFree, unsignedExponentScale))
                              varyMXScaleFreeTiles(scalePtr, tiledFree, compactKBlocks, kFast);
                          if(kFast)
                              restrideMXScaleBufferKFast(
                                  scalePtr, tiledFree, compactKBlocks, paddedKBlocks, scaleElemSize);
                          else // same row spread, with K blocks as the rows
                              restrideMXScaleBufferKFast(
                                  scalePtr, compactKBlocks, tiledFree, paddedFree, scaleElemSize);
                      }
                  }

                  // When the kernel needs a swizzled scale, build it in gpuInput.valid
                  // by applying generateMXInput's swizzle to the canonical scale
                  // (generation is seeded, so this matches regenerating with the
                  // layout); the cpuInput.valid copy stays canonical for the CPU
                  // reference.
                  if(swizzled2D && pristineScale.gpuInput.valid)
                  {
                      // The canonical scale is plain K-block order. Upload exactly its
                      // size (no pre-swizzle padding) so sanitizers and bounds checks can
                      // catch overreads.
                      std::vector<uint8_t> gpuScaleBuf(scaleDesc.totalAllocatedBytes(), 0);
                      for(size_t b = 0; b < batchCount; b++)
                          detail::swizzleMXScale2D(
                              gpuScaleBuf.data() + b * scaleBatchStrideBytes,
                              static_cast<uint8_t const*>(pristineScale.cpuInput.valid.get())
                                  + b * scaleBatchStrideBytes,
                              static_cast<int64_t>(tiledFree),
                              static_cast<int64_t>(paddedKBlocks));
                      invalidateGPUValid(pristineScale);
                      HIP_CHECK_EXC(hipMemcpy(pristineScale.gpuInput.valid.get(),
                                              gpuScaleBuf.data(),
                                              gpuScaleBuf.size(),
                                              hipMemcpyHostToDevice));
                      m_mxSwizzledDescriptor[scaleTensorEnum] = scaleDesc;
                      *preswizzledFlag                        = true;
                  }
                  else if(swizzleLayout != MXScaleLayout::None && pristineScale.gpuInput.valid)
                  {
                      // gfx950 2D tiles other than the 32x32 A scale (handled by the
                      // swizzled2D branch above) have no in-device layout. gfx1250 2D
                      // is the 1D dimk permute on the compressed (tiledFree ×
                      // K/MXBlock) tensor, which TDM consumes.
                      if(mxBlockFree > 1 && swizzleLayout != MXScaleLayout::GFX1250)
                          throw std::runtime_error(
                              "MXScaleFormat pre-swizzle is not supported with "
                              "MXBlockFree > 1 except GFX1250 InMemorySwizzle.");

                      size_t const eltSize
                          = DataTypeInfo::Get(scaleDesc.dataType()).elementSize;
                      size_t const canonicalScaleElems = scaleDesc.totalAllocatedElements();

                      // Both swizzles pad, so the staging buffer holds the padded
                      // result rather than the canonical size.
                      size_t const kExtentSw  = static_cast<size_t>(kIsRows ? rows : cols);
                      size_t const mnExtentSw = static_cast<size_t>(kIsRows ? cols : rows);
                      size_t const kBlocksSw
                          = (mxBlock > 0) ? (kExtentSw + mxBlock - 1) / mxBlock : 0;

                      // gfx1250 dimk pads the fast dim up to dimk = 128/mxBlock.
                      // Slow = MN, fast = K blocks in either orientation (the swizzle groups
                      // K blocks); 2D uses the free tiles for MN and the padded K blocks.
                      size_t slowDim = mnExtentSw;
                      size_t fastDim = kBlocksSw;
                      if(mxBlockFree > 1)
                      {
                          slowDim = tiledFree;
                          fastDim = paddedKBlocks;
                      }

                      // A broadcast scale (batch stride 0) is one tensor shared by every batch:
                      // swizzle it once. Stepping it per batch would write offset 0 from several
                      // threads at once, and in the 2D path swizzle the same bytes again.
                      size_t const swizzleBatches = scaleBatchStrideBytes > 0 ? batchCount : 1;

                      size_t swizzledScaleElems = canonicalScaleElems;
                      if(swizzleLayout == MXScaleLayout::GFX950)
                      {
                          size_t const padded
                              = DGen::preSwizzleScalesGFX950PaddedSize(mnExtentSw, kBlocksSw)
                                * batchCount;
                          if(padded > swizzledScaleElems)
                              swizzledScaleElems = padded;
                      }
                      else if(swizzleLayout == MXScaleLayout::GFX1250 && mxBlock > 0)
                      {
                          size_t const dimk = 128u / static_cast<size_t>(mxBlock);
                          size_t const paddedFast
                              = (dimk == 0) ? fastDim
                                            : ((fastDim + dimk - 1) / dimk) * dimk;
                          size_t const paddedElemsPerBatch = slowDim * paddedFast;
                          // Each batch is copied in at the descriptor's batch stride, into a
                          // device buffer sized from the descriptor. The descriptor pads K blocks
                          // to dimk like the swizzle does, so a batch fills its slot; the check
                          // guards a descriptor that does not.
                          size_t const slotBytes = swizzleBatches > 1
                                                       ? scaleBatchStrideBytes
                                                       : scaleDesc.totalAllocatedBytes();
                          if(paddedElemsPerBatch * eltSize > slotBytes)
                              throw std::runtime_error(
                                  "GFX1250 swizzled MX scales take "
                                  + std::to_string(paddedElemsPerBatch * eltSize)
                                  + " bytes per batch, more than the " + std::to_string(slotBytes)
                                  + " bytes the scale tensor holds per batch");
                          size_t const totalPaddedElems
                              = (batchCount - 1) * (scaleBatchStrideBytes / eltSize)
                                + paddedElemsPerBatch;
                          if(totalPaddedElems > swizzledScaleElems)
                              swizzledScaleElems = totalPaddedElems;
                      }
                      size_t const gpuScaleBytes = swizzledScaleElems * eltSize;
                      std::vector<uint8_t> gpuScaleBuf(gpuScaleBytes, 0);
                      if(mxBlockFree > 1)
                      {
                          // generateMXInput has no 2D seam. Canonical cpuInput is
                          // already downsampled; swizzle that tensor for the GPU.
                          // Each batch keeps its descriptor offset (as the 1D path
                          // does) and only its own footprint is copied and swizzled,
                          // so a padded batch stride neither shifts nor overreads.
                          size_t const batchFootprintBytes = slowDim * fastDim * eltSize;
                          if((batchCount - 1) * scaleBatchStrideBytes + batchFootprintBytes
                             > gpuScaleBytes)
                              throw std::runtime_error(
                                  "2D MX scale: batch footprint exceeds the scale buffer");
                          for(size_t b = 0; b < swizzleBatches; b++)
                          {
                              auto* dst = gpuScaleBuf.data() + b * scaleBatchStrideBytes;
                              auto* src
                                  = static_cast<uint8_t*>(pristineScale.cpuInput.valid.get())
                                    + b * scaleBatchStrideBytes;
                              size_t const srcBytes = (swizzleBatches > 1)
                                                          ? scaleBatchStrideBytes
                                                          : scaleDesc.totalAllocatedBytes();
                              if(kFast)
                                  std::memcpy(dst, src, std::min(srcBytes, batchFootprintBytes));
                              else
                              {
                                  // K-slow canonical scales are [K block][tile] at a row stride
                                  // of paddedFree; the swizzle reads [tile][K block].
                                  if(paddedKBlocks > 0
                                     && ((paddedKBlocks - 1) * paddedFree + tiledFree) * eltSize
                                            > srcBytes)
                                      throw std::runtime_error(
                                          "2D MX scale: K-slow batch exceeds the scale tensor");
                                  for(size_t kb = 0; kb < paddedKBlocks; kb++)
                                      for(size_t t = 0; t < tiledFree; t++)
                                          std::memcpy(dst + (t * paddedKBlocks + kb) * eltSize,
                                                      src + (kb * paddedFree + t) * eltSize,
                                                      eltSize);
                              }
                              applyMXScaleLayoutInPlace(dst,
                                                        slowDim * fastDim,
                                                        swizzleLayout,
                                                        slowDim,
                                                        fastDim,
                                                        mxBlock);
                          }
                      }
                      else
                      {
                          // An exception escaping an OpenMP region terminates the
                          // process, so keep the first one and rethrow after the loop.
                          std::exception_ptr swizzleError;
#pragma omp parallel for if(swizzleBatches > 1)
                          for(size_t b = 0; b < swizzleBatches; b++)
                          {
                              try
                              {
                                  auto const natural = naturalMXScaleFromCanonical(
                                      static_cast<uint8_t const*>(
                                          pristineScale.cpuInput.valid.get())
                                          + b * scaleBatchStrideBytes,
                                      naturalBytes,
                                      kFast,
                                      compactFree,
                                      compactKBlocks,
                                      paddedKBlocks,
                                      scaleElemSize,
                                      paddedFree);
                                  auto const swizzled
                                      = swizzleLayout == MXScaleLayout::GFX950
                                            ? swizzleScaleGFX950(
                                                  natural, rows, cols, kIsRows, mxBlock)
                                            : swizzleNaturalMXScaleGFX1250(
                                                  natural, rows, cols, mxBlock, kIsRows);
                                  std::memcpy(gpuScaleBuf.data() + b * scaleBatchStrideBytes,
                                              swizzled.data(),
                                              swizzled.size());
                              }
                              catch(...)
                              {
#pragma omp critical(mxScaleSwizzleError)
                                  {
                                      if(!swizzleError)
                                          swizzleError = std::current_exception();
                                  }
                              }
                          }
                          if(swizzleError)
                              std::rethrow_exception(swizzleError);
                      }
                      invalidateGPUValid(pristineScale);
                      HIP_CHECK_EXC(hipMemcpy(pristineScale.gpuInput.valid.get(),
                                              gpuScaleBuf.data(),
                                              gpuScaleBytes,
                                              hipMemcpyHostToDevice));
                      // Record that gpuInput.valid now contains a verified swizzled
                      // scale for this exact descriptor, so later solution passes can
                      // reuse it without re-permuting host data.
                      m_mxSwizzledDescriptor[scaleTensorEnum] = scaleDesc;
                      *preswizzledFlag = true;
                  }
              };

            // Warn when --init-mx-a/b differs from data init in a way Phase 1
            // cannot honour (e.g. Random scale with Bounded data, Trig/Serial).
            static std::atomic<bool> warnedScaleInitUnsupported{false};
            auto warnIfScaleInitUnsupported
                = [&](int dataTensorEnum, int scaleTensorEnum) {
                      if(abFromInitArray
                         || warnedScaleInitUnsupported.load(std::memory_order_relaxed))
                          return;
                      auto const& dataInit  = m_vdata[dataTensorEnum].init;
                      auto const& scaleInit = m_vdata[scaleTensorEnum].init;
                      if(canDecoupleMXScaleInit(dataInit, scaleInit))
                          return;
                      bool expected = false;
                      if(!warnedScaleInitUnsupported.compare_exchange_strong(
                             expected, true, std::memory_order_relaxed))
                          return;
                      std::cerr
                          << "Warning: --init-" << m_vdata[scaleTensorEnum].name << "="
                          << ToString(scaleInit) << " cannot be decoupled from --init-"
                          << m_vdata[dataTensorEnum].name << "=" << ToString(dataInit)
                          << " for MX generation; scale init is ignored. "
                          << "Supported decoupling: random-like data init (Random, "
                          "RandomNarrow, RandomNegPosLimited, UniformLowPrecision) with "
                          "constant scale init (Zero, One, Two, Max, NaN, Inf, BadInput, "
                          "BadOutput). This warning is shown once per process."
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
                              problem.transA(),
                              /*isMatrixA=*/true,
                              layoutA,
                              &m_mxPreswizzledA);
            }
            else
            {
                // A is non-MX: seed via the default initArray path so it doesn't
                // get skipped by the MX-aware default loop.
                if(m_mxDataGenerator == 1
                   && !IsMaf(m_vdata[ContractionProblemGemm::TENSOR::A].init))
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
                              problem.transB(),
                              /*isMatrixA=*/false,
                              layoutB,
                              &m_mxPreswizzledB);
            }
            else
            {
                // B is non-MX: same fallback as the A side.
                if(m_mxDataGenerator == 1
                   && !IsMaf(m_vdata[ContractionProblemGemm::TENSOR::B].init))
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

        // The generated bytes depend on the block size, so this must match the MX
        // runs being compared against (MXBlockA/B: 32) for A/B to come out identical.
        static constexpr size_t kNonMXGeneratorBlock = 32;

        void DataInitialization::initNonMXSideWithMXGenerator(int                     dataTensorEnum,
                                                              int                     scaleTensorEnum,
                                                              TensorDescriptor const& dataDesc,
                                                              bool                    transposed,
                                                              bool                    isMatrixA)
        {
            if(dataDesc.dataType() != rocisa::DataType::Float8
               && dataDesc.dataType() != rocisa::DataType::BFloat8)
                throw std::runtime_error(
                    "mx-data-generator=1 supports only Float8/BFloat8 non-MX A/B, got "
                    + TensileLite::ToString(dataDesc.dataType()));

            auto& pristine = m_vdata[dataTensorEnum].pristine[dataDesc.dataType()];
            if(pristine.initDescriptor[0] == dataDesc)
                return;
            pristine.initDescriptor[0] = dataDesc;
            ++m_inputEpoch; // non-MX host data rewritten

            size_t const rows       = dataDesc.sizes()[0];
            size_t const cols       = dataDesc.sizes()[1];
            size_t const stride     = dataDesc.strides()[1];
            size_t const batchCount = dataDesc.sizes().size() > 2 ? dataDesc.sizes()[2] : 1;
            size_t const batchStrideBytes
                = batchCount > 1
                      ? multiplyElementSize(dataDesc.strides()[2], dataDesc.elementBytes())
                      : 0;

            // Non-MX inputs have no scale tensor; the generator still emits one
            // E8M0 byte per block along K, which is discarded. K runs along the rows or
            // the columns depending on the operand, so size for either.
            size_t const         blk = kNonMXGeneratorBlock;
            std::vector<uint8_t> scratchScale(
                std::max((rows + blk - 1) / blk * cols, rows * ((cols + blk - 1) / blk)));

            for(size_t b = 0; b < batchCount; b++)
            {
                auto* dataPtr
                    = static_cast<uint8_t*>(pristine.cpuInput.valid.get()) + b * batchStrideBytes;
                generateMXInput(hipMxDataTypeForDataGenerator(dataDesc.dataType()),
                                hipMxScaleTypeForDataGenerator(rocisa::DataType::E8),
                                dataPtr,
                                scratchScale.data(),
                                rows,
                                cols,
                                stride,
                                transposed,
                                isMatrixA ? kNonMXGeneratorBlock : 1,
                                isMatrixA ? 1 : kNonMXGeneratorBlock,
                                isMatrixA,
                                MXScaleLayout::None,
                                initModeToMXMethod(m_vdata[dataTensorEnum].init),
                                -1.0f,
                                1.0f,
                                initModeToMXMethod(m_vdata[scaleTensorEnum].init),
                                /*seedIndex=*/0,
                                /*returnReference=*/false);
            }
        }
#else  // HIPBLASLT_ENABLE_MXDATAGENERATOR
        void DataInitialization::initializeMXData(ContractionProblemGemm const& /*problem*/)
        {
            // The MX data generator is disabled at build time. Reaching this
            // path means a problem requiring MX initialization was issued
            // against a build that doesn't include mxDataGenerator support.
            throw std::runtime_error(
                "MX data initialization requires HIPBLASLT_ENABLE_MXDATAGENERATOR=ON at build time");
        }

        void DataInitialization::initNonMXSideWithMXGenerator(int /*dataTensorEnum*/,
                                                              int /*scaleTensorEnum*/,
                                                              TensorDescriptor const& /*dataDesc*/,
                                                              bool /*transposed*/,
                                                              bool /*isMatrixA*/)
        {
            throw std::runtime_error(
                "mx-data-generator=1 requires HIPBLASLT_ENABLE_MXDATAGENERATOR=ON at build time");
        }
#endif // HIPBLASLT_ENABLE_MXDATAGENERATOR

        void DataInitialization::initializeConstantInputs(ContractionProblemGemm const& problem)
        {
            // Update constants if needed
            for(size_t i = 0; i < problem.constants().size(); i++)
            {
                auto& prop = m_cdata[i];
                if(prop.dataType != problem.constants()[i].dataType)
                {
                    prop.dataType = problem.constants()[i].dataType;
                    switch(prop.dataType)
                    {
                    case rocisa::DataType::Float:
                        prop.value = getValue<float>(prop.init, prop.freeValue);
                        break;
                    case rocisa::DataType::Double:
                        prop.value = getValue<double>(prop.init, prop.freeValue);
                        break;
                    case rocisa::DataType::Half:
                        prop.value = getValue<Half>(prop.init, prop.freeValue);
                        break;
                    case rocisa::DataType::Int32:
                        prop.value = getValue<int32_t>(prop.init, prop.freeValue);
                        break;
                    case rocisa::DataType::BFloat16:
                        prop.value = getValue<BFloat16>(prop.init, prop.freeValue);
                        break;
                    case rocisa::DataType::Int8:
                        prop.value = getValue<int8_t>(prop.init, prop.freeValue);
                        break;
                    case rocisa::DataType::ComplexFloat:
                        prop.value = getValue<std::complex<float>>(prop.init, prop.freeValue);
                        break;
                    case rocisa::DataType::ComplexDouble:
                        prop.value = getValue<std::complex<double>>(prop.init, prop.freeValue);
                        break;
                    case rocisa::DataType::Int8x4:
                        prop.value = getValue<Int8x4>(prop.init, prop.freeValue);
                        break;
                    case rocisa::DataType::Float8:
                        prop.value = getValue<Float8>(prop.init, prop.freeValue);
                        break;
                    case rocisa::DataType::BFloat8:
                        prop.value = getValue<BFloat8>(prop.init, prop.freeValue);
                        break;
                    case rocisa::DataType::Float8_fnuz:
                        prop.value = getValue<Float8_fnuz>(prop.init, prop.freeValue);
                        break;
                    case rocisa::DataType::BFloat8_fnuz:
                        prop.value = getValue<BFloat8_fnuz>(prop.init, prop.freeValue);
                        break;
#ifndef _WIN32
                    case rocisa::DataType::Float6:
                        prop.value = getValue<Float6x32>(prop.init, prop.freeValue);
                        break;
                    case rocisa::DataType::BFloat6:
                        prop.value = getValue<BFloat6x32>(prop.init, prop.freeValue);
                        break;
                    case rocisa::DataType::Float4:
                        prop.value = getValue<Float4x2>(prop.init, prop.freeValue);
                        break;
#endif // !_WIN32
                    case rocisa::DataType::E8:
                        prop.value = getValue<E8>(prop.init, prop.freeValue);
                        break;
                    case rocisa::DataType::Int4:
                    case rocisa::DataType::ComplexHalf:
                    case rocisa::DataType::ComplexBFloat16:
                    case rocisa::DataType::E5M3:
                    case rocisa::DataType::Int64:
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

                bool needMXSwizzle = false;
                bool unrollMajor = false;
                size_t MX = 0;
                if (i == ContractionProblemGemm::TENSOR::MXSA && problem.mxBlockA())
                {
                    needMXSwizzle = true;
                    unrollMajor = (problem.freeIndicesA()[0].i != 0);
                    MX = problem.mxBlockA();
                }
                else if (i == ContractionProblemGemm::TENSOR::MXSB && problem.mxBlockB())
                {
                    needMXSwizzle = true;
                    unrollMajor = (problem.freeIndicesB()[0].i != 0);
                    MX = problem.mxBlockB();
                }

                void* ptr{};

                if(needSwizzle)
                {
                    using Tensor = Tensor::Manipulation::Tensor;
                    // The K padding follows the selected kernel (subtile swizzle of F4: 32 B, else 64 B); with
                    // no solution yet (first call of a problem) use the 64 B layout, the next call restages.
                    const bool subtileSwizzle
                        = m_currentSolution != nullptr && m_currentSolution->sizeMapping.useSubtileImpl;
                    const bool padTo64Bytes
                        = detail::swizzledKPadsTo64Bytes(desc.dataType(), subtileSwizzle);
                    const auto geom = detail::swizzleStageGeometry(desc, padTo64Bytes);

                    auto swizzleKey = std::make_tuple(i,
                                                      toBitWidth(desc.dataType()),
                                                      geom.unrolledSize,
                                                      geom.tiledSize,
                                                      Size(geom.numBatch),
                                                      Size(geom.batchStride),
                                                      Size(geom.srcLd),
                                                      Size(geom.padUnitK));

                    if(g_swizzleCache.count(swizzleKey))
                    {
                        if(swizzleKey != g_swizzleCache.back())
                        {
                            Tensor& staged = g_swizzleCache.at(swizzleKey);
                            invalidateGPUValid(p);
                            ptr            = copyInputBuffers(desc,
                                                   p.gpuInput.valid.get(),
                                                   staged.as<void>(),
                                                   geom.totalNative,
                                                   hipMemcpyHostToDevice);
                        }
                        else
                        {
                            ptr = p.gpuInput.valid.get();
                        }
                    }
                    else
                    {
                        Tensor staged
                            = detail::stageSwizzledTensor(desc, p.cpuInput.valid.get(), geom);
                        invalidateGPUValid(p);
                        ptr = copyInputBuffers(desc,
                                               p.gpuInput.valid.get(),
                                               staged.as<void>(),
                                               geom.totalNative,
                                               hipMemcpyHostToDevice);
                        g_swizzleCache.emplace(swizzleKey, std::move(staged));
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
                    bool const isMXSA            = (i == ContractionProblemGemm::TENSOR::MXSA);
                    bool const isMXSB            = (i == ContractionProblemGemm::TENSOR::MXSB);
                    bool const preswizzledAlready = (isMXSA && m_mxPreswizzledA)
                                                    || (isMXSB && m_mxPreswizzledB);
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
                            mxScalesSwizzledByArch() && mxIt != m_mxSwizzledDescriptor.end()
                            && mxIt->second == desc)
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
                        using Tensor = Tensor::Manipulation::Tensor;
                        size_t batch = desc.sizes().size() > 2 ? desc.sizes()[2] : 1;

                        if (unrollMajor)
                        {
                            auto unrolledSize = desc.sizes()[0];
                            auto tiledSize    = desc.sizes()[1];
                            size_t dimk       = 128 / MX;
                            auto tmpTensor    = Tensor({batch, tiledSize, unrolledSize}, desc.elementBytes());
                            ::Tensor::Manipulation::Shape paddedShape{
                                batch, tiledSize, (unrolledSize + dimk - 1) / dimk * dimk};

                            memcpy(tmpTensor.as<void>(), p.cpuInput.valid.get(), tmpTensor.getNumBytes());
                            //Temporary hack
                            uint64_t padVal{};
                            auto     paddedTensor = ::Tensor::Manipulation::pad(
                                tmpTensor, paddedShape, &padVal, tmpTensor.getElementSize());
                            paddedTensor.reshape({batch,
                                                  paddedShape[1],
                                                  paddedShape[2] / dimk,
                                                  dimk});
                            Tensor permuted = permute(paddedTensor, {0, 2, 1, 3});
                            ptr             = copyInputBuffers(desc,
                                                   p.gpuInput.valid.get(),
                                                   permuted.as<void>(),
                                                   permuted.getDesc().flattenSize(),
                                                   hipMemcpyHostToDevice);
                        }
                        else
                        {
                            auto unrolledSize = desc.sizes()[1];
                            auto tiledSize    = desc.sizes()[0];
                            size_t dimk       = 128 / MX;
                            auto tmpTensor    = Tensor({batch, unrolledSize, tiledSize}, desc.elementBytes());
                            ::Tensor::Manipulation::Shape paddedShape{
                                batch, (unrolledSize + dimk - 1) / dimk * dimk, tiledSize};

                            memcpy(tmpTensor.as<void>(), p.cpuInput.valid.get(), tmpTensor.getNumBytes());
                            //Temporary hack
                            uint64_t padVal{};
                            auto     paddedTensor = ::Tensor::Manipulation::pad(
                                tmpTensor, paddedShape, &padVal, tmpTensor.getElementSize());
                            paddedTensor.reshape({batch,
                                                  paddedShape[1] / dimk,
                                                  dimk,
                                                  paddedShape[2]});
                            Tensor permuted = permute(paddedTensor, {0, 1, 3, 2});
                            ptr             = copyInputBuffers(desc,
                                                   p.gpuInput.valid.get(),
                                                   permuted.as<void>(),
                                                   permuted.getDesc().flattenSize(),
                                                   hipMemcpyHostToDevice);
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
            inputs->batchBias         = (void**)batchPtrs[ContractionProblemGemm::TENSOR::BIAS];
            inputs->batchGateResidual = (void**)batchPtrs[ContractionProblemGemm::TENSOR::GATE_RESIDUAL];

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
                // A problem built without a bias or scaleAlphaVec tensor gets a null pointer even
                // when another problem in the run allocated that buffer.
                if(problem.tensors()[ContractionProblemGemm::TENSOR::BIAS].empty())
                    inputs->bias = nullptr;
                if(problem.tensors()[ContractionProblemGemm::TENSOR::SCALEALPHAVEC].empty())
                    inputs->scaleAlphaVec = nullptr;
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
                    = std::min(maxRotatingBufferNum, static_cast<int32_t>(ceil((float)m_rotatingBuffer / rotatingSize)))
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
                          << ". Rotating num: " << rotatingNum
                          << ". rotatingSize: " << rotatingSize << std::endl;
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
                        newInputs.bias = castInputs->bias ? mem[i + 1][5].data.get() : nullptr;
                        newInputs.scaleAlphaVec
                            = castInputs->scaleAlphaVec ? mem[i + 1][6].data.get() : nullptr;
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
                    = std::min(maxRotatingBufferNum, static_cast<int32_t>(ceil((float)m_rotatingBuffer / rotatingSize)))
                      - 1; // Minus the original buffer.

                // <= 0 means don't rotating
                rotatingNum = std::max(0, rotatingNum);

                int32_t totalRotatingSizeNeeded = rotatingNum * rotatingSize;
                std::cout << "Rotating buffer set to: " << m_rotatingBuffer
                          << ". Rotating num: " << rotatingNum
                          << ". rotatingSize: " << rotatingSize << std::endl;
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
