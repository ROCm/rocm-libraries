// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once
#if HIPBLASLT_ENABLE_MXDATAGENERATOR

#include "DataInitialization.hpp"
#include "SwizzleStaging.hpp"
#include "TensorDataManipulation.hpp"
#include <mxDataGen.hpp>                          // hipDataType, generateMXInput
#include <mxDataGenerator/PreSwizzle.hpp>         // DGen::preSwizzleScalesGFX950 / GFX1250
#include <mxDataGenerator/dataTypeInfo.hpp>       // DGen::toFloat / toFloatPacked
#include <mxDataGenerator/ocp_e2m1_mxfp4.hpp>     // DGen::ocp_e2m1_mxfp4
#include <mxDataGenerator/ocp_e2m3_mxfp6.hpp>     // DGen::ocp_e2m3_mxfp6
#include <mxDataGenerator/ocp_e3m2_mxfp6.hpp>     // DGen::ocp_e3m2_mxfp6
#include <mxDataGenerator/ocp_e4m3_mxfp8.hpp>     // DGen::ocp_e4m3_mxfp8
#include <mxDataGenerator/ocp_e5m2_mxfp8.hpp>     // DGen::ocp_e5m2_mxfp8
#include <hip/hip_runtime.h>                      // HIP_R_*

#include <algorithm>
#include <cassert>
#include <cmath>                                  // std::ldexp
#include <cstdint>
#include <cstring>                                // std::memset
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <fstream>

namespace TensileLite
{
    namespace Client
    {
        namespace detail
        {
            // ----------------------------------------------------------------
            //  Maps Tensile MX *scale* element type to hipDataType for
            //  generateMXInput (mxDataGen).
            // ----------------------------------------------------------------
            inline hipDataType hipMxScaleTypeForDataGenerator(rocisa::DataType mxType)
            {
                switch(mxType)
                {
                case rocisa::DataType::Float8:
                    return HIP_R_8F_E4M3;
                case rocisa::DataType::E5M3:
                    return static_cast<hipDataType>(HIP_R_8F_E5M3_EXT);
                case rocisa::DataType::E8:
                case rocisa::DataType::None:
                    return HIP_R_8F_UE8M0;
                default:
                    throw std::runtime_error(
                        "initializeMXData: unsupported MX scale element type for generateMXInput");
                }
            }
            // ----------------------------------------------------------------
            //  MX *data*-element dtype mapper. generateMXInput() takes a
            //  hipDataType for the data tensor too:
            //    Float4  -> HIP_R_4F_E2M1   (OCP E2M1, 2 elems / byte)
            //    Float6  -> HIP_R_6F_E2M3   (OCP E2M3, 4 elems / 3 bytes)
            //    BFloat6 -> HIP_R_6F_E3M2   (OCP E3M2, 4 elems / 3 bytes)
            //    Float8  -> HIP_R_8F_E4M3   (OCP E4M3, 1 elem / byte)
            //    BFloat8 -> HIP_R_8F_E5M2   (OCP E5M2, 1 elem / byte)
            // ----------------------------------------------------------------
            inline hipDataType hipMxDataTypeForDataGenerator(rocisa::DataType dataType)
            {
                switch(dataType)
                {
                case rocisa::DataType::Float4:
                    return static_cast<hipDataType>(HIP_R_4F_E2M1);
                case rocisa::DataType::Float6:
                    return static_cast<hipDataType>(HIP_R_6F_E2M3);
                case rocisa::DataType::BFloat6:
                    return static_cast<hipDataType>(HIP_R_6F_E3M2);
                case rocisa::DataType::Float8:
                    return HIP_R_8F_E4M3;
                case rocisa::DataType::BFloat8:
                    return HIP_R_8F_E5M2;
                default:
                    throw std::runtime_error(
                        "initializeMXData: unsupported MX data element type for generateMXInput");
                }
            }
            // ----------------------------------------------------------------
            //  MXScaleHostLayout / selectMXScaleHostLayout
            //
            // Host layout of one MX scale tensor in the buffer the kernel reads.
            //   Canonical        : the canonical scale, uploaded as is.
            //   Gfx950Preswizzle : the gfx950 1xK pre-swizzle; depends on the kernel's
            //                      MFMA K, so the caller passes whether it applies.
            //   Gfx950Swizzled2D : the A scale of a 32 x 32 scaling tile: [free tile][K block]
            //                      bytes, with the K blocks of every 8-byte group interleaved
            //                      by MFMA K step (see mxScale32x32SwizzledKb). The canonical
            //                      scale is the same bytes in plain K-block order.
            //   Gfx1250          : the gfx1250 dimk permute.
            // ----------------------------------------------------------------
            enum class MXScaleHostLayout
            {
                Canonical,
                Gfx950Preswizzle,
                Gfx950Swizzled2D,
                Gfx1250,
            };

            inline MXScaleHostLayout selectMXScaleHostLayout(MXScaleLayout archLayout,
                                                             int32_t       mxScaleFormat,
                                                             bool          isMatrixA,
                                                             int64_t       mxBlock,
                                                             int64_t       mxBlockFree,
                                                             bool          gfx950PreswizzleApplies)
            {
                if(mxScaleFormat <= 0 || mxBlock == 0)
                    return MXScaleHostLayout::Canonical;
                if(archLayout == MXScaleLayout::GFX1250)
                    return MXScaleHostLayout::Gfx1250;
                if(archLayout != MXScaleLayout::GFX950)
                    return MXScaleHostLayout::Canonical;
                if(isMatrixA && isMX32x32AScale(mxBlockFree, mxBlock))
                    return MXScaleHostLayout::Gfx950Swizzled2D;
                return gfx950PreswizzleApplies ? MXScaleHostLayout::Gfx950Preswizzle
                                               : MXScaleHostLayout::Canonical;
            }

            // ----------------------------------------------------------------
            //  swizzleMXScale2D
            //
            // The gfx950 2D scale kernel reads, per lane, the two K blocks of one
            // MFMA K step with a single 2-byte LDS read, so the bytes of every
            // group of 8 K blocks are stored in the order of mxScale32x32SwizzledKb
            // (mxScaleSwizzle.hpp). The row stride (Kbp) is a multiple of 8, and
            // the buffer size does not change.
            // ----------------------------------------------------------------

            // Copies rows of plain K-block order from src into dst in the swizzled order.
            inline void swizzleMXScale2D(uint8_t*       dst,
                                         uint8_t const* src,
                                         int64_t        rows,
                                         int64_t        kBlocksPadded)
            {
                if(kBlocksPadded % 8 != 0)
                    throw std::runtime_error(
                        "the 2D MX scale K block pitch must be a multiple of 8");
                for(int64_t r = 0; r < rows; r++)
                    for(int64_t kb = 0; kb < kBlocksPadded; kb++)
                        dst[r * kBlocksPadded + ::mxScale32x32SwizzledKb(kb)]
                            = src[r * kBlocksPadded + kb];
            }

            // The generateMXInput / applyMXScaleLayoutInPlace swizzle a host layout needs.
            inline MXScaleLayout mxSwizzleOf(MXScaleHostLayout layout)
            {
                if(layout == MXScaleHostLayout::Gfx950Preswizzle)
                    return MXScaleLayout::GFX950;
                if(layout == MXScaleHostLayout::Gfx1250)
                    return MXScaleLayout::GFX1250;
                return MXScaleLayout::None;
            }

            // ----------------------------------------------------------------
            //  downsampleMXScaleFreeDim
            //
            // A 2D MX scaling tile shares one scale across mxBlockFree free-dim
            // elements, but DGen::ScaleBlockLayout only blocks one axis and always
            // emits one scale per free element. Collapse those groups here.
            //
            // The representative is the group maximum. The data bytes were quantized
            // against the scales being dropped, so a row whose scale grows scales its
            // products up by 2^(tile-own) and can overflow or lose accuracy; the caller
            // re-quantizes those rows (requantizeMXFp8ToTileScales). Byte-wise max is
            // exact for E8 (UE8M0, byte == unsigned exponent); other encodings take the
            // first element. Reference and kernel both read what this writes, so they
            // agree either way -- only value conditioning is lost, not consistency.
            // ----------------------------------------------------------------
            inline void downsampleMXScaleFreeDim(uint8_t*       dst,
                                                 uint8_t const* src,
                                                 size_t         compactFreeDim,
                                                 size_t         kBlocks,
                                                 size_t         mxBlockFree,
                                                 size_t         elemBytes,
                                                 bool           kFast,
                                                 bool           unsignedExponentScale)
            {
                if(mxBlockFree <= 1 || compactFreeDim == 0 || kBlocks == 0)
                    return;

                size_t const tiledFreeDim = (compactFreeDim + mxBlockFree - 1) / mxBlockFree;

                // kFast (bound dim at index 0 -> TN A / NT B) lays the buffer out as
                // [free][kBlock], so a free step skips a whole row of K-blocks.
                // Otherwise K-blocks are the slow axis.
                size_t const srcFreeStride = kFast ? kBlocks : 1;
                size_t const srcKStride    = kFast ? 1 : compactFreeDim;
                size_t const dstFreeStride = kFast ? kBlocks : 1;
                size_t const dstKStride    = kFast ? 1 : tiledFreeDim;

                bool const useMax = unsignedExponentScale && elemBytes == 1;

                for(size_t g = 0; g < tiledFreeDim; g++)
                {
                    size_t const fBegin = g * mxBlockFree;
                    size_t const fEnd   = std::min(fBegin + mxBlockFree, compactFreeDim);
                    for(size_t kb = 0; kb < kBlocks; kb++)
                    {
                        uint8_t const* best
                            = src + (fBegin * srcFreeStride + kb * srcKStride) * elemBytes;
                        if(useMax)
                        {
                            for(size_t f = fBegin + 1; f < fEnd; f++)
                            {
                                uint8_t const* cand
                                    = src + (f * srcFreeStride + kb * srcKStride) * elemBytes;
                                if(*cand > *best)
                                    best = cand;
                            }
                        }
                        std::memcpy(dst + (g * dstFreeStride + kb * dstKStride) * elemBytes,
                                    best,
                                    elemBytes);
                    }
                }
            }

            // ----------------------------------------------------------------
            //  requantizeMXFp8ToTileScales
            //
            // downsampleMXScaleFreeDim replaces a row's own E8 scale by its tile's
            // maximum, which is larger or equal. The row's FP8 codes are rescaled by
            // 2^-(tile-own) with round-to-nearest-even, so code * tileScale stays the
            // generated value and the row's products keep their magnitude. Without it
            // a row can grow by 2^(tile-own) and the inner-sum rounding of the scaled
            // MFMA exceeds the validation tolerance.
            // ----------------------------------------------------------------
            enum class MXFp8Kind
            {
                E4M3,
                E5M2,
            };

            // Largest finite magnitude code of the format.
            constexpr uint8_t mxFp8MaxFiniteCode(MXFp8Kind kind)
            {
                return kind == MXFp8Kind::E4M3 ? 0x7E : 0x7B;
            }

            constexpr int32_t mxFp8MantissaBits(MXFp8Kind kind)
            {
                return kind == MXFp8Kind::E4M3 ? 3 : 2;
            }

            constexpr int32_t mxFp8ExponentBias(MXFp8Kind kind)
            {
                return kind == MXFp8Kind::E4M3 ? 7 : 15;
            }

            // E4M3 has a NaN code and no infinity; E5M2 has both (exponent field all ones).
            inline bool isMXFp8NonFinite(uint8_t code, MXFp8Kind kind)
            {
                uint8_t const magnitude = code & 0x7F;
                return kind == MXFp8Kind::E4M3 ? magnitude == 0x7F : magnitude >= 0x7C;
            }

            // Value of a finite code.
            inline double decodeMXFp8Finite(uint8_t code, MXFp8Kind kind)
            {
                int32_t const manBits  = mxFp8MantissaBits(kind);
                int32_t const bias     = mxFp8ExponentBias(kind);
                int32_t const exponent = (code & 0x7F) >> manBits;
                int32_t const mantissa = code & ((1 << manBits) - 1);
                // The implicit leading one is absent in subnormals.
                double const magnitude = exponent == 0 ? std::ldexp(mantissa, 1 - bias - manBits)
                                                       : std::ldexp((1 << manBits) + mantissa,
                                                                    exponent - bias - manBits);
                return (code & 0x80) ? -magnitude : magnitude;
            }

            // Magnitude code (sign bit clear) nearest to a non-negative value, ties to even
            // code, saturating at the largest finite value.
            inline uint8_t encodeMXFp8Magnitude(double value, MXFp8Kind kind)
            {
                int32_t const manBits = mxFp8MantissaBits(kind);
                int32_t const bias    = mxFp8ExponentBias(kind);
                int32_t const minExp  = 1 - bias;
                // Subnormals share the lattice of the smallest normal binade, so each binade
                // holds steps of 2^(binade - manBits) and one code per step.
                int32_t const binade = value < std::ldexp(1.0, minExp) ? minExp : std::ilogb(value);
                double const  quantum = std::ldexp(1.0, binade - manBits);
                int32_t const steps   = static_cast<int32_t>(std::nearbyint(value / quantum));
                // The top step of a binade carries into the next exponent field, as wanted.
                int32_t const code = ((binade + bias - 1) << manBits) + steps;
                return static_cast<uint8_t>(std::min<int32_t>(code, mxFp8MaxFiniteCode(kind)));
            }

            // The code nearest to decode(code) * 2^-delta. NaN, infinity and delta <= 0 keep
            // the code; a result that rounds to zero keeps the sign.
            inline uint8_t requantizeMXFp8Code(uint8_t code, int32_t delta, MXFp8Kind kind)
            {
                if(delta <= 0 || isMXFp8NonFinite(code, kind))
                    return code;
                double const magnitude = std::fabs(decodeMXFp8Finite(code, kind));
                double const scaled    = std::ldexp(magnitude, -delta);
                return (code & 0x80) | encodeMXFp8Magnitude(scaled, kind);
            }

            // Re-quantizes the FP8 data of every row (free element) in every K block from its
            // own scale (ownScale, one per free element, as generateMXInput emits them) to the
            // scale of its tile (tileScale, as downsampleMXScaleFreeDim writes them). Rows with
            // an unchanged scale, or whose own or tile scale is NaN (0xFF), are skipped. The
            // data element (free f, k) is at f * dataStride + k when kFast, else
            // k * dataStride + f.
            inline void requantizeMXFp8ToTileScales(uint8_t*       data,
                                                    size_t         dataStride,
                                                    uint8_t const* ownScale,
                                                    uint8_t const* tileScale,
                                                    size_t         compactFreeDim,
                                                    size_t         kExtent,
                                                    size_t         mxBlock,
                                                    size_t         mxBlockFree,
                                                    bool           kFast,
                                                    MXFp8Kind      kind)
            {
                size_t const kBlocks        = (kExtent + mxBlock - 1) / mxBlock;
                size_t const tiledFreeDim   = (compactFreeDim + mxBlockFree - 1) / mxBlockFree;
                size_t const ownFreeStride  = kFast ? kBlocks : 1;
                size_t const ownKStride     = kFast ? 1 : compactFreeDim;
                size_t const tileFreeStride = kFast ? kBlocks : 1;
                size_t const tileKStride    = kFast ? 1 : tiledFreeDim;
                size_t const dataFreeStride = kFast ? dataStride : 1;
                size_t const dataKStride    = kFast ? 1 : dataStride;

                for(size_t f = 0; f < compactFreeDim; f++)
                {
                    for(size_t kb = 0; kb < kBlocks; kb++)
                    {
                        int32_t const own = ownScale[f * ownFreeStride + kb * ownKStride];
                        int32_t const tile
                            = tileScale[(f / mxBlockFree) * tileFreeStride + kb * tileKStride];
                        if(own == 0xFF || tile == 0xFF)
                            continue;
                        size_t const kEnd = std::min(kExtent, (kb + 1) * mxBlock);
                        for(size_t k = kb * mxBlock; k < kEnd; k++)
                        {
                            uint8_t& code = data[f * dataFreeStride + k * dataKStride];
                            code          = requantizeMXFp8Code(code, tile - own, kind);
                        }
                    }
                }
            }

            // Whether downsampleMXScaleFreeDim keeps each tile's largest E8 scale (passed as its
            // unsignedExponentScale). The MAF data modes prescribe their scale distribution, and
            // a tile maximum skews it: with two free elements per tile, P(scale <= median) drops
            // from 1/2 to 1/4. Their data codes do not depend on the scale (MAF2.0 draws each
            // scale on its own; MAF1.0 and unit scale are constant), so they keep the first scale
            // of each tile, which is itself one draw from the prescribed distribution.
            inline bool takeMXScaleTileMax(InitMode dataInit, bool unsignedExponentScale)
            {
                return unsignedExponentScale && !IsMaf(dataInit);
            }

            // Whether initOneMXSide applies varyMXScaleFreeTiles: random-like scale
            // init on E8 scales with a free-dim block above one. The MAF data modes
            // prescribe their scales (MAF1.0 0.5, MAF2.0 drawn, unit scale 1.0), so
            // they are never varied.
            inline bool shouldVaryMXScaleFreeTiles(InitMode dataInit,
                                                   InitMode scaleInit,
                                                   size_t   mxBlockFree,
                                                   bool     unsignedExponentScale)
            {
                return mxBlockFree > 1 && unsignedExponentScale && IsRandomLike(scaleInit)
                       && !IsMaf(dataInit);
            }

            // ----------------------------------------------------------------
            //  varyMXScaleFreeTiles
            //
            // Random-like data with a mirrored scale init quantizes every block
            // against the same exponent, so after downsampleMXScaleFreeDim every
            // 2D tile holds 0x7F and a kernel that reads the wrong scale row still
            // validates. Offset each E8 by a small exponent (-2..2) that differs
            // between neighbouring free tiles and K-blocks. The data bytes are
            // untouched; kernel and reference read the same scales, so products
            // only move by a power of two. 0x00 / 0xFF (zero / NaN) are kept.
            // Layout matches downsampleMXScaleFreeDim's dst (compact K-blocks).
            // ----------------------------------------------------------------
            inline void varyMXScaleFreeTiles(uint8_t* scale,
                                             size_t   tiledFreeDim,
                                             size_t   kBlocks,
                                             bool     kFast)
            {
                size_t const freeStride = kFast ? kBlocks : 1;
                size_t const kStride    = kFast ? 1 : tiledFreeDim;
                for(size_t g = 0; g < tiledFreeDim; g++)
                {
                    for(size_t kb = 0; kb < kBlocks; kb++)
                    {
                        uint8_t& b = scale[g * freeStride + kb * kStride];
                        if(b == 0x00 || b == 0xFF)
                            continue;
                        // Steps by 1 (mod 5) per free tile, so adjacent rows differ.
                        int const delta = static_cast<int>((g + 2 * kb) % 5) - 2;
                        b = static_cast<uint8_t>(std::clamp(static_cast<int>(b) + delta, 1, 254));
                    }
                }
            }
            // ----------------------------------------------------------------
            //  decodeE8M0  : matches mxScaleElementAsFloat(rocisa::DataType::E8,..)
            //                used by Reference.cpp - keep them in sync.
            //  decodeMXElement : thin dispatch over DGen::toFloatPacked / toFloat
            //                for supported MX element types.
            // ----------------------------------------------------------------
            inline float decodeE8M0(uint8_t b)
            {
                if(b == 0x00) return 0.0f;
                if(b == 0xFF) return std::numeric_limits<float>::quiet_NaN();
                return std::ldexp(1.0f, static_cast<int>(b) - 127);
            }
            // ----------------------------------------------------------------
            //  naturalMXScaleFromCanonical : inverse of restrideMXScaleBufferKFast.
            //                Recovers the scales generateMXInput emits for one
            //                batch (unpadded, pre-swizzle) from the canonical copy.
            //  swizzleNaturalMXScaleGFX1250 : the swizzle generateMXInput applies to
            //                those scales on gfx1250; rows/cols are the data tensor's
            //                sizes()[0] / sizes()[1], kIsRows whether K runs along rows.
            // ----------------------------------------------------------------
            // paddedFree is the canonical stride between K blocks of a K-slow layout (the
            // descriptor pads the free dimension on gfx950); 0 means compactFree.
            inline std::vector<uint8_t> naturalMXScaleFromCanonical(uint8_t const* canonical,
                                                                    size_t         naturalBytes,
                                                                    bool           kFast,
                                                                    size_t         compactFree,
                                                                    size_t         compactKBlocks,
                                                                    size_t         paddedKBlocks,
                                                                    size_t         elemBytes,
                                                                    size_t         paddedFree = 0)
            {
                std::vector<uint8_t> natural(naturalBytes);
                if(kFast && compactKBlocks != paddedKBlocks)
                {
                    size_t const compactRow = compactKBlocks * elemBytes;
                    size_t const paddedRow  = paddedKBlocks * elemBytes;
                    for(size_t f = 0; f < compactFree; f++)
                        std::memcpy(
                            natural.data() + f * compactRow, canonical + f * paddedRow, compactRow);
                }
                else if(!kFast && paddedFree != 0 && paddedFree != compactFree)
                {
                    size_t const compactRow = compactFree * elemBytes;
                    size_t const paddedRow  = paddedFree * elemBytes;
                    for(size_t kb = 0; kb < compactKBlocks; kb++)
                        std::memcpy(natural.data() + kb * compactRow,
                                    canonical + kb * paddedRow,
                                    compactRow);
                }
                else
                {
                    std::memcpy(natural.data(), canonical, naturalBytes);
                }
                return natural;
            }
            inline std::vector<uint8_t>
                swizzleNaturalMXScaleGFX1250(std::vector<uint8_t> const& natural,
                                             size_t                      rows,
                                             size_t                      cols,
                                             size_t                      mxBlock,
                                             bool                        kIsRows)
            {
                if(mxBlock == 0)
                    return natural;
                // natural is [MN][K block] with K along the rows and [K block][MN] with K
                // along the columns, one scale per partial trailing K block included.
                size_t const kExtent  = kIsRows ? rows : cols;
                size_t const mnExtent = kIsRows ? cols : rows;
                size_t const kBlocks  = (kExtent + mxBlock - 1) / mxBlock;
                if(natural.size() != mnExtent * kBlocks)
                    throw std::runtime_error("MX scales do not form an MN by K block grid: "
                                             + std::to_string(mnExtent) + " x "
                                             + std::to_string(kBlocks) + " covers "
                                             + std::to_string(mnExtent * kBlocks) + " of "
                                             + std::to_string(natural.size()) + " scales");
                // The swizzle groups K blocks in every orientation (one lane's scale register
                // holds the 128 / mxBlock K blocks of a WMMA K step), so it reads [MN][K block],
                // as the in-memory swizzle of the canonical scales in prepareGPUInputs does.
                if(kIsRows)
                    return DGen::preSwizzleScalesGFX1250(natural, mnExtent, kBlocks, mxBlock);
                std::vector<uint8_t> mnMajor(natural.size());
                for(size_t kb = 0; kb < kBlocks; ++kb)
                    for(size_t mn = 0; mn < mnExtent; ++mn)
                        mnMajor[mn * kBlocks + kb] = natural[kb * mnExtent + mn];
                return DGen::preSwizzleScalesGFX1250(mnMajor, mnExtent, kBlocks, mxBlock);
            }
            inline float decodeMXElement(rocisa::DataType dataType,
                                         uint8_t const*   scalePtr,
                                         uint8_t const*   dataPtr,
                                         size_t           scaleIndex,
                                         size_t           elemIndex)
            {
                switch(dataType)
                {
                case rocisa::DataType::Float4:  // OCP E2M1, packed 2/byte
                    return DGen::toFloatPacked<DGen::ocp_e2m1_mxfp4>(
                        scalePtr, dataPtr, scaleIndex, elemIndex);
                case rocisa::DataType::Float6:  // OCP E2M3, packed 4/3 bytes
                    return DGen::toFloatPacked<DGen::ocp_e2m3_mxfp6>(
                        scalePtr, dataPtr, scaleIndex, elemIndex);
                case rocisa::DataType::BFloat6: // OCP E3M2, packed 4/3 bytes
                    return DGen::toFloatPacked<DGen::ocp_e3m2_mxfp6>(
                        scalePtr, dataPtr, scaleIndex, elemIndex);
                case rocisa::DataType::Float8:  // OCP E4M3
                    return DGen::toFloat<DGen::ocp_e4m3_mxfp8>(
                        scalePtr, dataPtr, scaleIndex, elemIndex);
                case rocisa::DataType::BFloat8: // OCP E5M2
                    return DGen::toFloat<DGen::ocp_e5m2_mxfp8>(
                        scalePtr, dataPtr, scaleIndex, elemIndex);
                default:
                    return std::numeric_limits<float>::quiet_NaN();
                }
            }
            // ----------------------------------------------------------------
            //  Forensic dump (debug-only). Writes four text files for one MX
            //  side. See file comment in DataInitialization.cpp for layout.
            //
            // Usage:
            //      dumpMXSideForDebug("dbg_A",
            //                         tensorA.dataType(),
            //                         pristineA.cpuInput.valid.get(),
            //                         problem.a(),
            //                         pristineE8A.cpuInput.valid.get(),
            //                         problem.mxsa(),
            //                         problem.mxBlockA());
            // ----------------------------------------------------------------
            inline void dumpMXSideForDebug(std::string const&      prefix,
                                           rocisa::DataType        dataType,
                                           void const*             dataPtr,
                                           TensorDescriptor const& tensor,
                                           void const*             scalePtr,
                                           TensorDescriptor const& scaleTensor,
                                           size_t                  mxBlock)
            {
                assert(tensor.sizes().size() <= 2
                       || (tensor.sizes().size() == 3 && tensor.sizes()[2] == 1));
                assert(scaleTensor.sizes().size() <= 2
                       || (scaleTensor.sizes().size() == 3 && scaleTensor.sizes()[2] == 1));
                auto const* dp = static_cast<uint8_t const*>(dataPtr);
                auto const* sp = static_cast<uint8_t const*>(scalePtr);
                size_t const dataBytes  = tensor.totalAllocatedBytes();
                size_t const scaleBytes = scaleTensor.totalAllocatedBytes();
                {   // (1) raw data bytes
                    std::ofstream f(prefix + "_data_bytes.txt");
                    f << std::hex << std::setfill('0');
                    for(size_t i = 0; i < dataBytes; ++i)
                        f << "0x" << std::setw(8) << i << "  0x" << std::setw(2)
                          << static_cast<unsigned>(dp[i]) << '\n';
                }
                {   // (2) raw scale bytes
                    std::ofstream f(prefix + "_scale_bytes.txt");
                    f << std::hex << std::setfill('0');
                    for(size_t i = 0; i < scaleBytes; ++i)
                        f << "0x" << std::setw(8) << i << "  0x" << std::setw(2)
                          << static_cast<unsigned>(sp[i]) << '\n';
                }
                {   // (3) scale decoded as float
                    std::ofstream f(prefix + "_scale_float.txt");
                    f << std::scientific << std::setprecision(9);
                    for(size_t i = 0; i < scaleBytes; ++i)
                        f << std::dec << i << ' ' << decodeE8M0(sp[i]) << '\n';
                }
                {   // (4) data as decoded float matrix
                    std::ofstream f(prefix + "_data_float.txt");
                    f << std::scientific << std::setprecision(9);
                    size_t const rows  = tensor.sizes()[0];
                    size_t const cols  = tensor.sizes()[1];
                    size_t const dStr0 = tensor.strides()[0];
                    size_t const dStr1 = tensor.strides()[1];
                    size_t const sStr0 = scaleTensor.strides()[0];
                    size_t const sStr1 = scaleTensor.strides()[1];
                    for(size_t r = 0; r < rows; ++r)
                    {
                        for(size_t c = 0; c < cols; ++c)
                        {
                            size_t const elemIdx = r * dStr0 + c * dStr1;
                            size_t const sR      = mxBlock ? (r / mxBlock) : 0;
                            size_t const sC      = c;
                            size_t const sIdx    = sR * sStr0 + sC * sStr1;
                            f << decodeMXElement(dataType, sp, dp, sIdx, elemIdx);
                            f << (c + 1 == cols ? '\n' : ' ');
                        }
                    }
                }
            }

        } // namespace detail
    } // namespace Client
} // namespace TensileLite
#endif // HIPBLASLT_ENABLE_MXDATAGENERATOR
