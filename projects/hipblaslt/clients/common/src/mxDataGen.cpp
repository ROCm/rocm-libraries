// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "mxDataGen.hpp"
#include "mx_tile128x4.hpp"
#include <mxDataGenerator/DataGenerator.hpp>
#include <mxDataGenerator/PreSwizzle.hpp>
#include <mxDataGenerator/dataTypeInfo.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

namespace
{
    // OCP FP4 E2M1 max-normal magnitude; the "uniform_low_precision" init
    // method draws uniformly from [-FP4E2M1Max, FP4E2M1Max].
    constexpr double FP4E2M1Max = 6.0;

    // Per-DTYPE integer range for the legacy "rand_int" init method, mirroring
    // the hand-tuned ranges in `random_int<T>` (see hipblaslt_init_device.cpp).
    // Each range fits inside the DTYPE's max normal so satConvertToType doesn't
    // saturate.
    inline std::pair<int, int> randIntRangeFor(hipDataType dataType)
    {
        switch(static_cast<int>(dataType))
        {
        case static_cast<int>(HIP_R_4F_E2M1):
            return {-4, 4};
        case static_cast<int>(HIP_R_6F_E2M3):
            return {-7, 7};
        case static_cast<int>(HIP_R_6F_E3M2):
            return {-28, 28};
        case static_cast<int>(HIP_R_8F_E4M3):
        case static_cast<int>(HIP_R_8F_E5M2):
        default:
            return {1, 10};
        }
    }

    // Per-DTYPE std_dev for the legacy "norm_dist" init method. MX block scaling
    // pre-normalises each block to ~[-1, 1], so on FP4 std=1 lands ~20% of
    // samples in the round-to-zero bin; widening to 5 cuts that to ~4% (measured).
    // Other MX widths are already tight enough at std=1.
    inline double normDistStdDevFor(hipDataType dataType)
    {
        switch(static_cast<int>(dataType))
        {
        case static_cast<int>(HIP_R_4F_E2M1):
            return 5.0;
        default:
            return 1.0;
        }
    }
} // namespace

namespace
{
    using namespace DGen;

    // Base seed of the maf2_0 MX streams: 2^31 above the non-MX maf2_0 base (1713573849), so
    // the two families of mt19937(seed + 32 * index + thread) streams never meet.
    constexpr uint32_t kMaf2_0MXSeed = 1713573849u + 0x80000000u;

    void applyInitMethodString(DataGeneratorOptions&  opt,
                               std::string_view const initMethod,
                               hipDataType            dataType,
                               float                  min_val,
                               float                  max_val,
                               hipDataType            scaleType    = HIP_R_8F_UE8M0,
                               uint64_t               elementCount = 0,
                               uint32_t               seedIndex    = 0)
    {
        opt.min         = initMethod == "uniform_01" ? 0. : (initMethod == "hpl" ? -.5 : min_val);
        opt.max         = initMethod == "uniform_01" ? 1. : (initMethod == "hpl" ? .5 : max_val);
        opt.forceDenorm = false;

        if(initMethod == "Sequential")
            opt.initMode = DataInitMode(Sequential{});
        else if(initMethod == "RowIndex")
            opt.initMode = DataInitMode(RowIndex{});
        else if(initMethod == "ColIndex")
            opt.initMode = DataInitMode(ColIndex{});
        else if(initMethod == "Checkerboard")
            opt.initMode = DataInitMode(Checkerboard{});
        else if(initMethod == "ScaledDiagonal")
            opt.initMode = DataInitMode(ScaledDiagonal{});
        else if(initMethod == "Identity")
            opt.initMode = DataInitMode(Identity{});
        else if(initMethod == "Ones")
            opt.initMode = DataInitMode(Ones{});
        else if(initMethod == "Zeros" || initMethod == "zero")
            opt.initMode = DataInitMode(Zeros{});
        else if(initMethod == "Twos")
            opt.initMode = DataInitMode(Twos{});
        else if(initMethod == "NegOnes")
            opt.initMode = DataInitMode(NegOnes{});
        else if(initMethod == "MaxVals")
            opt.initMode = DataInitMode(MaxVals{});
        else if(initMethod == "DenormMins")
            opt.initMode = DataInitMode(DenormMins{});
        else if(initMethod == "DenormMaxs")
            opt.initMode = DataInitMode(DenormMaxs{});
        else if(initMethod == "NaNs")
            opt.initMode = DataInitMode(NaNs{});
        else if(initMethod == "Infs")
            opt.initMode = DataInitMode(Infs{});
        // integer_exact generates bounded values and then replaces them (makeIntegerExactMX).
        else if(initMethod == "Bounded" || initMethod == "uniform_01" || initMethod == "hpl"
                || initMethod == "integer_exact")
            opt.initMode = DataInitMode(Bounded{});
        else if(initMethod == "uniform_low_precision")
        {
            opt.min      = -FP4E2M1Max;
            opt.max      = FP4E2M1Max;
            opt.initMode = DataInitMode(Bounded{});
        }
        else if(initMethod == "TrigonometricFromFloat" || initMethod == "trig_float")
            opt.initMode = DataInitMode(TrigonometricFromFloat{});
        else if(initMethod == "norm_dist")
            opt.initMode = DataInitMode(NormalFromFloat{0.0, normDistStdDevFor(dataType)});
        else if(initMethod == "rand_int")
        {
            auto const range = randIntRangeFor(dataType);
            opt.initMode     = DataInitMode(RandInt{range.first, range.second});
        }
        else if(initMethod == "maf1_0")
        {
            // MAF1.0: A = sin(idx), B = cos(idx), idx = i + j * rows + batch * rows * cols of the
            // stored matrix (seedIndex = abc + 3 * batch); every block scale 0.5.
            Maf1_0 mode;
            mode.useCos      = seedIndex % 3 != 0;
            mode.indexOffset = uint64_t(seedIndex / 3) * elementCount;
            opt.initMode     = DataInitMode(mode);
        }
        else if(initMethod == "maf2_0")
        {
            // MAF2.0: E8M0 block scales are 2^Binomial; FP4 with a UE4M3 or UE5M3 scale takes
            // N(0.34375, 0.08) scales instead.
            Maf2_0 mode;
            mode.normalScale = static_cast<int>(dataType) == static_cast<int>(HIP_R_4F_E2M1)
                               && (scaleType == HIP_R_8F_E4M3
                                   || scaleType == static_cast<hipDataType>(HIP_R_8F_E5M3_EXT));
            opt.initMode = DataInitMode(mode);
        }
        else if(initMethod == "maf2_0_unit_scale")
        {
            // MAF2.0 X=1 rows (MXFP8, FP4): every block scale 1.0, N(0,1) data.
            Maf2_0 mode;
            mode.unitScaleNormalData = true;
            opt.initMode             = DataInitMode(mode);
        }
        else
            throw std::runtime_error(
                std::string("generateMXInput: unsupported initMethod '")
                + std::string(initMethod)
                + "'. Supported methods: Bounded/uniform_01, hpl, "
                  "uniform_low_precision, "
                  "TrigonometricFromFloat/trig_float, norm_dist, rand_int, maf1_0, "
                  "maf2_0, maf2_0_unit_scale, "
                  "Sequential, RowIndex, ColIndex, Checkerboard, ScaledDiagonal, "
                  "Identity, Ones, Zeros/zero, Twos, NegOnes, MaxVals, "
                  "DenormMins, DenormMaxs, NaNs, Infs.");
    }

    void applyScaleInitMethodString(DataGeneratorOptions&  opt,
                                    std::string_view const scaleInitMethod,
                                    hipDataType            dataType)
    {
        // Optional decoupled scale init: when scaleInitMethod differs from the
        // data init and canDecoupleScaleInit() approves the pairing, wire the
        // scale generator to scaleInitMethod instead of mirroring data init.
        if(scaleInitMethod.empty())
            return;

        DataGeneratorOptions scaleOpt;
        applyInitMethodString(scaleOpt, scaleInitMethod, dataType, -1.0f, 1.0f);
        if(!canDecoupleScaleInit(opt.initMode, scaleOpt.initMode))
            return;
        opt.scaleInitMode = scaleOpt.initMode;
    }
} // namespace

template <typename DT>
std::vector<uint8_t> unpackData(std::vector<uint8_t> const& packedBytes, size_t elementCount)
{
    // Only F4 and F6 need to unpack data.
    static_assert(std::is_same_v<DT, DGen::ocp_e2m1_mxfp4>
                  || std::is_same_v<DT, DGen::ocp_e2m1_mxfp4_e5m3>
                  || std::is_same_v<DT, DGen::ocp_e2m1_mxfp4_e4m3>
                  || std::is_same_v<DT, DGen::ocp_e3m2_mxfp6>
                  || std::is_same_v<DT, DGen::ocp_e2m3_mxfp6>);

    if constexpr(std::is_same_v<DT, DGen::ocp_e3m2_mxfp6>
                 || std::is_same_v<DT, DGen::ocp_e2m3_mxfp6>)
    {
        std::vector<uint8_t> unpackedDataBytes(elementCount);
        for(size_t i = 0; i < elementCount; ++i)
        {
            size_t const bitOffset = i * 6;
            size_t const byteIndex = bitOffset / 8;
            size_t const bitIndex  = bitOffset % 8;

            uint16_t word = 0;
            if(byteIndex < packedBytes.size())
                word |= static_cast<uint16_t>(packedBytes[byteIndex]);
            if(byteIndex + 1 < packedBytes.size())
                word |= static_cast<uint16_t>(packedBytes[byteIndex + 1]) << 8;

            unpackedDataBytes[i] = static_cast<uint8_t>((word >> bitIndex) & 0x3F);
        }
        return unpackedDataBytes;
    }
    else
    {
        std::vector<uint8_t> unpackedDataBytes(elementCount);
        for(size_t i = 0; i < elementCount; ++i)
        {
            size_t const  byteIndex = i / 2;
            uint8_t const b = (byteIndex < packedBytes.size()) ? packedBytes[byteIndex] : 0;
            unpackedDataBytes[i]
                = static_cast<uint8_t>((i % 2 == 0) ? (b & 0x0F) : ((b >> 4) & 0x0F));
        }
        return unpackedDataBytes;
    }
}

template <typename DT>
void packData(std::vector<uint8_t> const& dataBytes, uint8_t* packedData)
{
    // Only F4 and F6 need to pack data.
    static_assert(std::is_same_v<DT, DGen::ocp_e2m1_mxfp4>
                  || std::is_same_v<DT, DGen::ocp_e2m1_mxfp4_e5m3>
                  || std::is_same_v<DT, DGen::ocp_e2m1_mxfp4_e4m3>
                  || std::is_same_v<DT, DGen::ocp_e3m2_mxfp6>
                  || std::is_same_v<DT, DGen::ocp_e2m3_mxfp6>);

    if constexpr(std::is_same_v<DT, DGen::ocp_e3m2_mxfp6>
                 || std::is_same_v<DT, DGen::ocp_e2m3_mxfp6>)
    {
        size_t const elementCount = dataBytes.size();
        size_t const packedSize   = (elementCount * 6 + 7) / 8;
        std::memset(packedData, 0, packedSize);

        for(size_t i = 0; i < elementCount; ++i)
        {
            uint16_t const v = static_cast<uint16_t>(dataBytes[i] & 0x3F);
            size_t const   bitOffset = i * 6;
            size_t const   byteIndex = bitOffset / 8;
            size_t const   bitIndex  = bitOffset % 8;

            if(byteIndex >= packedSize)
                break;

            uint16_t word = static_cast<uint16_t>(packedData[byteIndex]);
            if(byteIndex + 1 < packedSize)
                word |= static_cast<uint16_t>(packedData[byteIndex + 1]) << 8;

            uint16_t const mask = static_cast<uint16_t>(0x3F) << bitIndex;
            word                = static_cast<uint16_t>((word & ~mask) | (v << bitIndex));

            packedData[byteIndex] = static_cast<uint8_t>(word & 0xFF);
            if(byteIndex + 1 < packedSize)
                packedData[byteIndex + 1] = static_cast<uint8_t>((word >> 8) & 0xFF);
        }
    }
    else
    {
        size_t const elementCount = dataBytes.size();
        size_t const packedSize   = (elementCount + 1) / 2;
        std::memset(packedData, 0, packedSize);

        for(size_t i = 0; i < elementCount; ++i)
        {
            size_t const  byteIndex = i / 2;
            uint8_t const v         = static_cast<uint8_t>(dataBytes[i] & 0x0F);

            if(i % 2 == 0)
                packedData[byteIndex] = static_cast<uint8_t>((packedData[byteIndex] & 0xF0) | v);
            else
                packedData[byteIndex]
                    = static_cast<uint8_t>((packedData[byteIndex] & 0x0F) | (v << 4));
        }
    }
}

/**
 * @brief Align data with scale and return reference floats
 *
 * mxDataGenerator returns data and scale in which every consecutive
 * 32 data share a scale (i.e., data 0-31 use scale 0, data 32-63 use
 * scale 1, etc.). But when doing matrix multiplication with non-transpose
 * matrix A or transpose matrix B, the data and scale are accessed in a
 * different order (see the example in comment below). This function
 * re-arranges the data to let the data use the correct scale.
 * Note, the passed-in dataBytes will be changed due to the rearrangement.
 *
 * @return float values of generated MX type data aligned with scale, or an
 *         empty vector when returnReference is false (the data is still re-arranged)
 */
template <typename DT>
std::vector<float> getAlignedFloat(std::vector<uint8_t>&              dataBytes,
                                   std::vector<uint8_t> const&        scaleBytes,
                                   std::array<DGen::index_t, 2> const sizes,
                                   int                                elementsPerMXBlock,
                                   bool                               isMatrixA,
                                   bool                               returnReference)
{
    std::vector<float>   refFloat(returnReference ? sizes[0] * sizes[1] : 0, 0.0);
    std::vector<uint8_t> alignedDataBytes(dataBytes.size());

    if(isMatrixA) // non-transpose
    {
        int M = sizes[0];
        int K = sizes[1];

        int const tailStartM
            = (M % elementsPerMXBlock != 0) ? (M / elementsPerMXBlock) * elementsPerMXBlock : M;

#pragma omp parallel for
        for(size_t mk = 0; mk < static_cast<size_t>(M * K); ++mk)
        {
            auto const m             = static_cast<int>(mk % static_cast<size_t>(M));
            auto const k             = static_cast<int>(mk / static_cast<size_t>(M));
            auto const kBlock        = k / elementsPerMXBlock;
            auto const offsetInBlock = k - kBlock * elementsPerMXBlock;
            auto const scale_id      = kBlock * M + m;
            auto const data_id       = (m >= tailStartM)
                                           ? mk
                                           : static_cast<size_t>(scale_id) * elementsPerMXBlock
                                                 + offsetInBlock;

            alignedDataBytes[mk] = dataBytes[data_id];
            if(returnReference)
                refFloat[mk] = DGen::toFloat<DT>(scaleBytes.data(),
                                                 dataBytes.data(),
                                                 scale_id,
                                                 static_cast<DGen::index_t>(data_id));
        }
        std::swap(dataBytes, alignedDataBytes);
    }
    else // transpose matrixB
    {
        int N = sizes[0];
        int K = sizes[1];

        int const tailStartN
            = (N % elementsPerMXBlock != 0) ? (N / elementsPerMXBlock) * elementsPerMXBlock : N;

#pragma omp parallel for
        for(size_t kn = 0; kn < static_cast<size_t>(K * N); ++kn)
        {
            auto const k             = static_cast<int>(kn / static_cast<size_t>(N));
            auto const n             = static_cast<int>(kn % static_cast<size_t>(N));
            auto const kBlock        = k / elementsPerMXBlock;
            auto const offsetInBlock = k - kBlock * elementsPerMXBlock;
            auto const scale_id      = kBlock * N + n;
            auto const data_id       = (n >= tailStartN)
                                           ? kn
                                           : static_cast<size_t>(scale_id) * elementsPerMXBlock
                                                 + offsetInBlock;

            alignedDataBytes[kn] = dataBytes[data_id];
            if(returnReference)
                refFloat[kn] = DGen::toFloat<DT>(scaleBytes.data(),
                                                 dataBytes.data(),
                                                 scale_id,
                                                 static_cast<DGen::index_t>(data_id));
        }
        std::swap(dataBytes, alignedDataBytes);
    }
    return refFloat;
}

template <typename DT>
constexpr bool isMXFp6
    = std::is_same_v<DT, DGen::ocp_e2m3_mxfp6> || std::is_same_v<DT, DGen::ocp_e3m2_mxfp6>;

// Small integers in the fp8 or fp6 elements (A in {0, 1, 2}, B in {-2, ..., 2}) and E8M0 scales
// of 1, 2 or 4 chosen per block, so every dequantized value is an exact integer and a read of the
// wrong scale changes the result. The bounds are kIntegerExactMXMaxElement and
// kIntegerExactMXMaxScale in mxDataGen.hpp.
template <typename DT>
void makeIntegerExactMX(std::vector<uint8_t>& dataBytes,
                        std::vector<uint8_t>& scaleBytes,
                        bool                  isMatrixA)
{
    constexpr bool e4m3 = std::is_same_v<DT, DGen::ocp_e4m3_mxfp8>;
    constexpr bool e5m2 = std::is_same_v<DT, DGen::ocp_e5m2_mxfp8>;
    constexpr bool e2m3 = std::is_same_v<DT, DGen::ocp_e2m3_mxfp6>;
    if constexpr(!e4m3 && !e5m2 && !isMXFp6<DT>)
    {
        throw std::runtime_error(
            "integer_exact MX data supports fp8 (E4M3, E5M2) and fp6 (E2M3, E3M2) elements only");
    }
    else
    {
        // Encodings of -2, -1, 0, 1 and 2.
        constexpr uint8_t e4m3Codes[5] = {0xC0, 0xB8, 0x00, 0x38, 0x40};
        constexpr uint8_t e5m2Codes[5] = {0xC0, 0xBC, 0x00, 0x3C, 0x40};
        constexpr uint8_t e2m3Codes[5] = {0x30, 0x28, 0x00, 0x08, 0x10};
        constexpr uint8_t e3m2Codes[5] = {0x30, 0x2C, 0x00, 0x0C, 0x10};
        const uint8_t* codes = e4m3 ? e4m3Codes : e5m2 ? e5m2Codes : e2m3 ? e2m3Codes : e3m2Codes;
        auto              mix          = [](uint64_t x) {
            x ^= x >> 33;
            x *= 0xff51afd7ed558ccdULL;
            x ^= x >> 33;
            x *= 0xc4ceb9fe1a85ec53ULL;
            return x ^ (x >> 33);
        };
        const uint64_t salt = isMatrixA ? 0x41 : 0x42;
        // fp6 elements are packed four to three bytes, LSB first.
        std::vector<uint8_t>  fp6Elements(isMXFp6<DT> ? dataBytes.size() * 8 / 6 : 0);
        std::vector<uint8_t>& elements = isMXFp6<DT> ? fp6Elements : dataBytes;
        for(size_t i = 0; i < elements.size(); i++)
        {
            const uint64_t h = mix(i * 131 + salt);
            const int      v = isMatrixA ? int(h % 3) : int(h % 5) - 2;
            elements[i]      = codes[v + 2];
        }
        if constexpr(isMXFp6<DT>)
            packData<DT>(fp6Elements, dataBytes.data());
        for(size_t i = 0; i < scaleBytes.size(); i++)
            scaleBytes[i] = uint8_t(127 + mix(i * 137 + salt + 2) % 3);
    }
}

std::vector<float> restrideReference(std::vector<float> dense,
                                      size_t             rows,
                                      size_t             cols,
                                      size_t             stride)
{
    if(stride == rows)
        return dense;

    std::vector<float> strided(stride * cols);
    for(size_t col = 0; col < cols; ++col)
        std::memcpy(strided.data() + col * stride,
                    dense.data() + col * rows,
                    rows * sizeof(float));
    return strided;
}

template <typename DT>
void restrideMXData(std::vector<uint8_t> const& unpackedDense,
                    void*                       data,
                    size_t                      rows,
                    size_t                      cols,
                    size_t                      stride)
{
    if(stride == rows)
    {
        if constexpr(std::is_same_v<DT, DGen::ocp_e5m2_mxfp8>
                     || std::is_same_v<DT, DGen::ocp_e4m3_mxfp8>)
            std::memcpy(data, unpackedDense.data(), unpackedDense.size());
        else
            packData<DT>(unpackedDense, static_cast<uint8_t*>(data));
        return;
    }

    size_t const outputElements = stride * (cols - 1) + rows;
    if constexpr(std::is_same_v<DT, DGen::ocp_e5m2_mxfp8>
                 || std::is_same_v<DT, DGen::ocp_e4m3_mxfp8>)
    {
        auto* output = static_cast<uint8_t*>(data);
        std::memset(output, 0, outputElements);
        for(size_t col = 0; col < cols; ++col)
            std::memcpy(output + col * stride, unpackedDense.data() + col * rows, rows);
    }
    else
    {
        std::vector<uint8_t> stridedUnpacked(outputElements);
        for(size_t col = 0; col < cols; ++col)
            std::memcpy(stridedUnpacked.data() + col * stride,
                        unpackedDense.data() + col * rows,
                        rows);
        packData<DT>(stridedUnpacked, static_cast<uint8_t*>(data));
    }
}

std::vector<uint8_t> swizzleScaleGFX950(std::vector<uint8_t> const& scaleBytes,
                                       size_t                     rows,
                                       size_t                     cols,
                                       bool                       kIsRows,
                                       size_t                     mxBlock)
{
    size_t const kExtent = kIsRows ? rows : cols;

    // When K runs along the columns the generator blocks along the contiguous MN
    // dimension instead, so a partial trailing K block has no representation: the
    // scales it emits describe MN blocks, not K blocks. The grid check below only
    // catches that when the counts fail to factor, which depends on MN. At M = 64,
    // K = 33 the 66 scales divide by kBlocks = 2 and pass it, leaving the reference
    // to index a 64 by 2 grid into 66 entries. Reject the shape itself.
    if(!kIsRows && mxBlock > 0 && kExtent % mxBlock != 0)
        throw std::runtime_error(
            "GFX950 scales with K along the columns require K to be a multiple of "
            + std::to_string(mxBlock) + ", got " + std::to_string(kExtent));

    size_t const kBlocks  = mxBlock > 0 ? (kExtent + mxBlock - 1) / mxBlock : 0;
    size_t const mnExtent = (kBlocks > 0 && scaleBytes.size() % kBlocks == 0)
                                ? scaleBytes.size() / kBlocks
                                : (kIsRows ? cols : rows);

    // Check the grid before the transpose indexes mnExtent * kBlocks entries.
    if(mnExtent * kBlocks != scaleBytes.size())
        throw std::runtime_error("GFX950 scales do not form an MN by K block grid: "
                                 + std::to_string(mnExtent) + " x " + std::to_string(kBlocks)
                                 + " covers " + std::to_string(mnExtent * kBlocks) + " of "
                                 + std::to_string(scaleBytes.size()) + " scales");

    // The swizzle reads its input as [MN][K block]. A K-contiguous operand's
    // natural scales are already in that order; a free-dim contiguous one's
    // are [K block][MN] and must be transposed first.
    std::vector<uint8_t> mnMajorScaleBytes;
    if(!kIsRows)
    {
        mnMajorScaleBytes.resize(scaleBytes.size());
        for(size_t kb = 0; kb < kBlocks; ++kb)
            for(size_t mn = 0; mn < mnExtent; ++mn)
                mnMajorScaleBytes[mn * kBlocks + kb] = scaleBytes[kb * mnExtent + mn];
    }
    std::vector<uint8_t> const& swizzleInput = kIsRows ? scaleBytes : mnMajorScaleBytes;

    return DGen::preSwizzleScalesGFX950(
        swizzleInput, {/*numScaleRows=*/mnExtent, /*numScaleCols=*/kBlocks});
}

template <typename T, typename DT>
std::vector<float> generateData(T                           dgen,
                                void*                       data,
                                void*                       scale,
                                std::vector<DGen::index_t>  sizes,
                                std::vector<DGen::index_t>  strides,
                                uint32_t                    seed,
                                DGen::DataGeneratorOptions& opt,
                                int                         elementsPerMXBlock,
                                bool                        isTranspose,
                                bool                        isMatrixA,
                                MXScaleLayout               scaleLayout,
                                bool                        integerExact,
                                bool                        returnReference)
{
    using namespace DGen;

    if(strides[1] < sizes[0])
        throw std::invalid_argument(
            "MX leading dimension must be at least the stored row count");

    // The non-K-major reference indexes scales canonically, whereas these device
    // swizzles use a different grid. Do not return inconsistent exact reference values.
    if(integerExact && scaleLayout != MXScaleLayout::None && isMatrixA != isTranspose)
        throw std::runtime_error(
            "integer_exact MX data with swizzled scales requires K along the stored rows");

    // Non-K-major integer_exact (non-transposed A, transposed B) realigns through
    // getAlignedFloat. A partial trailing K block makes that helper form a data index one
    // past the packed buffer (rows=64, cols=33, block 32 indexes 2112 of 2112 elements).
    // Refuse before generating or writing. The helper repair is a separate change; rand_int
    // on the base branch has the same indexing and stays out of scope here.
    if(integerExact && isMatrixA != isTranspose && elementsPerMXBlock > 0
       && static_cast<size_t>(sizes[1]) % static_cast<size_t>(elementsPerMXBlock) != 0)
        throw std::runtime_error(
            "integer_exact MX data with K along the columns requires K to be a multiple of "
            + std::to_string(elementsPerMXBlock) + ", got " + std::to_string(sizes[1]));

    dgen.setSeed(seed);
    dgen.generate(sizes, {1, sizes[0]}, opt);

    std::vector<uint8_t> dataBytes = dgen.getDataBytes();
    std::vector<uint8_t> scaleBytes = dgen.getScaleBytes();
    if(integerExact)
        makeIntegerExactMX<DT>(dataBytes, scaleBytes, isMatrixA);

    // Apply per-architecture scale swizzle on top of the natural-packed
    // scales mxDataGenerator wrote. Layouts are mutually exclusive by
    // construction (single enum), so no validation is needed here.
    size_t const scaleRows = (elementsPerMXBlock > 0)
                                 ? (static_cast<size_t>(sizes[0]) + static_cast<size_t>(elementsPerMXBlock)
                                    - 1)
                                       / static_cast<size_t>(elementsPerMXBlock)
                                 : 0;
    size_t const scaleCols = static_cast<size_t>(sizes[1]);

    // Holds the arch-specific swizzled order the device consumes; empty when the
    // layout needs no swizzle. scaleBytes is deliberately left in the generator's
    // natural order because getAlignedFloat below indexes it canonically as
    // scale_id = kBlock * MN + mn.
    std::vector<uint8_t> swizzledScaleBytes;

    switch(scaleLayout)
    {
    case MXScaleLayout::GFX950:
        swizzledScaleBytes = swizzleScaleGFX950(
            scaleBytes,
            sizes[0],
            sizes[1],
            isMatrixA == isTranspose,
            elementsPerMXBlock > 0 ? static_cast<size_t>(elementsPerMXBlock) : 0);
        break;
    case MXScaleLayout::GFX1250:
        if(elementsPerMXBlock > 0)
        {
            swizzledScaleBytes
                = DGen::preSwizzleScalesGFX1250(scaleBytes,
                                                /*slowDim=*/scaleCols,
                                                /*fastDim=*/scaleRows,
                                                /*mxBlock=*/static_cast<size_t>(
                                                    elementsPerMXBlock));
        }
        break;
    case MXScaleLayout::Tile128x4:
    {
        bool const kIsRows = (isMatrixA && isTranspose) || (!isMatrixA && !isTranspose);
        if(!kIsRows || elementsPerMXBlock <= 0
           || static_cast<size_t>(sizes[0]) % static_cast<size_t>(elementsPerMXBlock) != 0)
            throw std::runtime_error("128x4 scales require K along the stored rows, in whole "
                                     "blocks");
        size_t const kBlocks
            = static_cast<size_t>(sizes[0]) / static_cast<size_t>(elementsPerMXBlock);
        swizzledScaleBytes = mx_tile128x4::shuffleScales(
            scaleBytes, /*rows=*/static_cast<size_t>(sizes[1]), kBlocks);
        break;
    }
    case MXScaleLayout::None:
        break;
    }

    std::vector<uint8_t> const& deviceScaleBytes
        = swizzledScaleBytes.empty() ? scaleBytes : swizzledScaleBytes;
    std::memcpy(scale, deviceScaleBytes.data(), deviceScaleBytes.size() * sizeof(uint8_t));

    // Maf1_0 already writes element (i, j) of the stored matrix at i + j * stride with its
    // sin/cos(i + j * row) code, and every block has the same scale. getAlignedFloat's reordering
    // only exists to pair runs of data with their block scale, so it would just move elements
    // away from their index; keep the generator's layout and reference instead.
    bool const maf1_0 = std::holds_alternative<DGen::Maf1_0>(opt.initMode);
    if((isMatrixA && isTranspose) || (!isMatrixA && !isTranspose) || maf1_0)
    {
        // For (1) transposed matrixA and (2) non-transposed matrixB,
        // return the reference float directly since they are aligned already.
        // FP4/FP6 generator bytes are packed, so restride them as unpacked elements.
        if constexpr(std::is_same_v<DT, DGen::ocp_e5m2_mxfp8>
                     || std::is_same_v<DT, DGen::ocp_e4m3_mxfp8>)
            restrideMXData<DT>(dataBytes, data, sizes[0], sizes[1], strides[1]);
        else
            restrideMXData<DT>(unpackData<DT>(dataBytes, sizes[0] * sizes[1]),
                                data,
                                sizes[0],
                                sizes[1],
                                strides[1]);

        if(!returnReference)
            return {};
        if(!integerExact)
            return restrideReference(
                dgen.getReferenceFloat(), sizes[0], sizes[1], strides[1]);

        // The generator's reference floats describe its own values, which integerExact replaced.
        // Recompute the dense logical reference from the replacement bytes, then apply the caller's
        // leading dimension below.
        size_t const count
            = static_cast<size_t>(sizes[0]) * static_cast<size_t>(sizes[1]);
        std::vector<float> ref(count);
        for(size_t idx = 0; idx < count; idx++)
        {
            auto const dataIndex  = static_cast<DGen::index_t>(idx);
            auto const scaleIndex = dgen.scaleIndexForData(dataIndex);
            if constexpr(isMXFp6<DT>)
                ref[idx] = DGen::toFloatPacked<DT>(
                    scaleBytes.data(), dataBytes.data(), scaleIndex, dataIndex);
            else
                ref[idx]
                    = DGen::toFloat<DT>(scaleBytes.data(), dataBytes.data(), scaleIndex, dataIndex);
        }
        return restrideReference(std::move(ref), sizes[0], sizes[1], strides[1]);
    }

    // For types smaller than 8-bit, mxDataGenerator returns packed data (i.e., two FP4 will be
    // stored in a uint8_t), so unpacking the data is required before converting them to float
    if constexpr(std::is_same_v<DT, DGen::ocp_e5m2_mxfp8>
                 || std::is_same_v<DT, DGen::ocp_e4m3_mxfp8>)
    {
        auto ret = getAlignedFloat<DT>(dataBytes,
                                       scaleBytes,
                                       {sizes[0], sizes[1]},
                                       elementsPerMXBlock,
                                       isMatrixA,
                                       returnReference);
        restrideMXData<DT>(dataBytes, data, sizes[0], sizes[1], strides[1]);
        if(!returnReference)
            return {};
        return restrideReference(std::move(ret), sizes[0], sizes[1], strides[1]);
    }
    else if constexpr(std::is_same_v<DT, DGen::ocp_e3m2_mxfp6>
                      || std::is_same_v<DT, DGen::ocp_e2m3_mxfp6>)
    {
        size_t const elementCount = static_cast<size_t>(sizes[0]) * static_cast<size_t>(sizes[1]);
        auto         unpackedDataBytes = unpackData<DT>(dataBytes, elementCount);
        auto         ret               = getAlignedFloat<DT>(unpackedDataBytes,
                                                             scaleBytes,
                                                             {sizes[0], sizes[1]},
                                                             elementsPerMXBlock,
                                                             isMatrixA,
                                                             returnReference);
        // GPU expects the data are packed in the caller's padded leading dimension.
        restrideMXData<DT>(unpackedDataBytes, data, sizes[0], sizes[1], strides[1]);
        if(!returnReference)
            return {};
        return restrideReference(std::move(ret), sizes[0], sizes[1], strides[1]);
    }
    else if constexpr(std::is_same_v<DT, DGen::ocp_e2m1_mxfp4>
                      || std::is_same_v<DT, DGen::ocp_e2m1_mxfp4_e5m3>
                      || std::is_same_v<DT, DGen::ocp_e2m1_mxfp4_e4m3>)
    {
        size_t const elementCount = static_cast<size_t>(sizes[0]) * static_cast<size_t>(sizes[1]);
        auto         unpackedDataBytes = unpackData<DT>(dataBytes, elementCount);
        auto         ret               = getAlignedFloat<DT>(unpackedDataBytes,
                                                             scaleBytes,
                                                             {sizes[0], sizes[1]},
                                                             elementsPerMXBlock,
                                                             isMatrixA,
                                                             returnReference);
        // GPU expects the data are packed in the caller's padded leading dimension.
        restrideMXData<DT>(unpackedDataBytes, data, sizes[0], sizes[1], strides[1]);
        if(!returnReference)
            return {};
        return restrideReference(std::move(ret), sizes[0], sizes[1], strides[1]);
    }
    else
    {
        throw std::runtime_error("Unsupported data types in MX data generation!");
    }
}

/**
 * @brief CPU path for MX matrix/scale initialization.
 *
 * Generates packed data and scale bytes on the host, optionally applies
 * arch-specific scale swizzle (GFX950 / GFX1250), and returns the
 * dequantized reference float vector callers validate against (empty when
 * returnReference is false, for callers that do not use it).
 */
std::vector<float> generateMXInput(hipDataType            dataType,
                                   hipDataType            scaleType,
                                   void*                  data,
                                   void*                  scale,
                                   uint64_t               row,
                                   uint64_t               col,
                                   uint64_t               stride,
                                   bool                   isTranspose,
                                   int const              scaleBlockRowSize,
                                   int const              scaleBlockColSize,
                                   bool                   isMatrixA,
                                   MXScaleLayout          scaleLayout,
                                   std::string_view const initMethod,
                                   float                  min_val,
                                   float                  max_val,
                                   std::string_view const scaleInitMethod,
                                   uint32_t               seedIndex,
                                   bool                   returnReference)
{
    using namespace DGen;

    DataGeneratorOptions opt;
    opt.blockScaling = scaleBlockRowSize * scaleBlockColSize;
    applyInitMethodString(
        opt, initMethod, dataType, min_val, max_val, scaleType, row * col, seedIndex);
    applyScaleInitMethodString(opt, scaleInitMethod, dataType);

    // maf2_0 salts the seed per matrix and batch (seedIndex = abc + 3 * batch) from its own
    // base, so its streams differ between A and B and between batches, and stay clear of the
    // non-MX maf2_0 streams that start at 1713573849. Other methods keep the single seed.
    const bool     maf2_0 = initMethod == "maf2_0" || initMethod == "maf2_0_unit_scale";
    const uint32_t seed   = maf2_0 ? kMaf2_0MXSeed + 32u * seedIndex : 1713573849;

    std::vector<index_t> sizes = {row, col};
    std::vector<index_t> strides;

    strides.push_back(1);
    strides.push_back(stride);

    auto const elementsPerMXBlock = scaleBlockRowSize * scaleBlockColSize;

    if(dataType == HIP_R_8F_E5M2)
    {
        DGen::DataGenerator<DGen::ocp_e5m2_mxfp8> dgen;
        return generateData<decltype(dgen), DGen::ocp_e5m2_mxfp8>(dgen,
                                                                  data,
                                                                  scale,
                                                                  sizes,
                                                                  strides,
                                                                  seed,
                                                                  opt,
                                                                  elementsPerMXBlock,
                                                                  isTranspose,
                                                                  isMatrixA,
                                                                  scaleLayout,
                                                                  initMethod == "integer_exact",
                                                                  returnReference);
    }
    else if(dataType == HIP_R_8F_E4M3)
    {
        DGen::DataGenerator<DGen::ocp_e4m3_mxfp8> dgen;
        return generateData<decltype(dgen), DGen::ocp_e4m3_mxfp8>(dgen,
                                                                  data,
                                                                  scale,
                                                                  sizes,
                                                                  strides,
                                                                  seed,
                                                                  opt,
                                                                  elementsPerMXBlock,
                                                                  isTranspose,
                                                                  isMatrixA,
                                                                  scaleLayout,
                                                                  initMethod == "integer_exact",
                                                                  returnReference);
    }
    else if(static_cast<hipDataType>(dataType) == HIP_R_6F_E2M3)
    {
        DGen::DataGenerator<DGen::ocp_e2m3_mxfp6> dgen;
        return generateData<decltype(dgen), DGen::ocp_e2m3_mxfp6>(dgen,
                                                                  data,
                                                                  scale,
                                                                  sizes,
                                                                  strides,
                                                                  seed,
                                                                  opt,
                                                                  elementsPerMXBlock,
                                                                  isTranspose,
                                                                  isMatrixA,
                                                                  scaleLayout,
                                                                  initMethod == "integer_exact",
                                                                  returnReference);
    }
    else if(static_cast<hipDataType>(dataType) == HIP_R_6F_E3M2)
    {
        DGen::DataGenerator<DGen::ocp_e3m2_mxfp6> dgen;
        return generateData<decltype(dgen), DGen::ocp_e3m2_mxfp6>(dgen,
                                                                  data,
                                                                  scale,
                                                                  sizes,
                                                                  strides,
                                                                  seed,
                                                                  opt,
                                                                  elementsPerMXBlock,
                                                                  isTranspose,
                                                                  isMatrixA,
                                                                  scaleLayout,
                                                                  initMethod == "integer_exact",
                                                                  returnReference);
    }
    else if(static_cast<hipDataType>(dataType) == HIP_R_4F_E2M1)
    {
        if(scaleType == HIP_R_8F_E4M3)
        {
            DGen::DataGenerator<DGen::ocp_e2m1_mxfp4_e4m3> dgen;
            return generateData<decltype(dgen), DGen::ocp_e2m1_mxfp4_e4m3>(dgen,
                                                                           data,
                                                                           scale,
                                                                           sizes,
                                                                           strides,
                                                                           seed,
                                                                           opt,
                                                                           elementsPerMXBlock,
                                                                           isTranspose,
                                                                           isMatrixA,
                                                                           scaleLayout,
                                                                           initMethod
                                                                               == "integer_exact",
                                                                           returnReference);
        }
        else if(scaleType == static_cast<hipDataType>(HIP_R_8F_E5M3_EXT))
        {
            DGen::DataGenerator<DGen::ocp_e2m1_mxfp4_e5m3> dgen;
            return generateData<decltype(dgen), DGen::ocp_e2m1_mxfp4_e5m3>(dgen,
                                                                           data,
                                                                           scale,
                                                                           sizes,
                                                                           strides,
                                                                           seed,
                                                                           opt,
                                                                           elementsPerMXBlock,
                                                                           isTranspose,
                                                                           isMatrixA,
                                                                           scaleLayout,
                                                                           initMethod
                                                                               == "integer_exact",
                                                                           returnReference);
        }
        else
        {
            DGen::DataGenerator<DGen::ocp_e2m1_mxfp4> dgen;
            return generateData<decltype(dgen), DGen::ocp_e2m1_mxfp4>(dgen,
                                                                      data,
                                                                      scale,
                                                                      sizes,
                                                                      strides,
                                                                      seed,
                                                                      opt,
                                                                      elementsPerMXBlock,
                                                                      isTranspose,
                                                                      isMatrixA,
                                                                      scaleLayout,
                                                                      initMethod == "integer_exact",
                                                                      returnReference);
        }
    }
    else
    {
        throw std::runtime_error("Unsupported data types in MX data generation!");
    }
}

// Decoded OCP E4M3 magnitudes of the non-NaN codes 0..0x7E, which increase with the code.
static std::array<float, 127> const& e4m3MagnitudeTable()
{
    static std::array<float, 127> const table = [] {
        std::array<float, 127> values{};
        for(int32_t code = 0; code < 127; code++)
        {
            int32_t const exponent = code >> 3;
            int32_t const mantissa = code & 7;
            // Subnormals are mantissa / 8 * 2^-6, normals (1 + mantissa / 8) * 2^(exponent - 7).
            values[code] = exponent == 0 ? std::ldexp(static_cast<float>(mantissa), -9)
                                         : std::ldexp(static_cast<float>(8 + mantissa),
                                                      exponent - 10);
        }
        return values;
    }();
    return table;
}

// Round-to-nearest-even of a non-negative value onto the E4M3 magnitude codes 0..0x7E.
static uint8_t nearestE4M3Magnitude(float value)
{
    std::array<float, 127> const& table = e4m3MagnitudeTable();
    auto const                    above = std::upper_bound(table.begin(), table.end(), value);
    if(above == table.begin())
        return 0;
    if(above == table.end())
        return 0x7E;
    int32_t const below    = static_cast<int32_t>(above - table.begin()) - 1;
    int32_t const upper    = below + 1;
    double const  downDist = static_cast<double>(value) - table[below];
    double const  upDist   = static_cast<double>(table[upper]) - value;
    if(downDist != upDist)
        return static_cast<uint8_t>(downDist < upDist ? below : upper);
    return static_cast<uint8_t>(below % 2 == 0 ? below : upper);
}

// One scale per 32 rows of M and K block: the byte-wise maximum of the compact scales of the
// existing rows of the group (the last group may be partial). Scales only increase, so
// requantizing against the maximum can only shrink an element. The result is [row group][k block].
static std::vector<uint8_t> collapseScalesToBlocks32x32(std::vector<uint8_t> const& compactScale,
                                                        int64_t                     m,
                                                        int64_t                     kBlocks)
{
    std::vector<uint8_t> blockScale(((m + 31) / 32) * kBlocks, 0);
    for(int64_t row = 0; row < m; row++)
        for(int64_t kb = 0; kb < kBlocks; kb++)
        {
            uint8_t& best = blockScale[(row / 32) * kBlocks + kb];
            best          = std::max(best, compactScale[row * kBlocks + kb]);
        }
    return blockScale;
}

// Requantizes the E4M3 elements of every row (K contiguous) from the scale it was generated
// against to the 32x32 block scale, and returns what the kernel sees: the requantized element
// times 2^(scale - 127). Scales only increase, so every element shrinks by a power of two
// before it is rounded back to E4M3, and the reference is exactly what the kernel computes.
// A NaN code (magnitude 0x7F, outside the magnitude table) cannot come from the generator and
// throws.
static std::vector<float> requantizeA32x32(uint8_t*                    data,
                                           int64_t                     k,
                                           int64_t                     m,
                                           std::vector<uint8_t> const& compactScale,
                                           std::vector<uint8_t> const& blockScale)
{
    std::array<float, 127> const& table   = e4m3MagnitudeTable();
    int64_t const                 kBlocks = (k + 31) / 32;
    std::vector<float>            ref(k * m);
    for(int64_t row = 0; row < m; row++)
        for(int64_t col = 0; col < k; col++)
        {
            int64_t const kBlock   = col / 32;
            int32_t const newScale = blockScale[(row / 32) * kBlocks + kBlock];
            int32_t const oldScale = compactScale[row * kBlocks + kBlock];
            uint8_t&      code     = data[col + row * k];
            int32_t const magnitudeCode = code & 0x7F;
            if(magnitudeCode == 0x7F)
                throw std::runtime_error("the generator emitted a NaN E4M3 element");
            if(newScale != oldScale)
            {
                // Double, as the scaled magnitude can leave the float range.
                float const shrunk = static_cast<float>(
                    std::ldexp(static_cast<double>(table[magnitudeCode]), oldScale - newScale));
                code = static_cast<uint8_t>((code & 0x80) | nearestE4M3Magnitude(shrunk));
            }
            float const magnitude = static_cast<float>(
                std::ldexp(static_cast<double>(table[code & 0x7F]), newScale - 127));
            ref[col + row * k]    = (code & 0x80) ? -magnitude : magnitude;
        }
    return ref;
}

std::vector<float> generateMXInputA32x32(hipDataType      dataType,
                                         void*            data,
                                         void*            scale,
                                         uint64_t         k,
                                         uint64_t         m,
                                         std::string_view initMethod,
                                         uint32_t         seedIndex)
{
    if(dataType != HIP_R_8F_E4M3)
        throw std::invalid_argument("the 32x32 A scale requires fp8 E4M3 data");
    if(k == 0 || m == 0)
        throw std::invalid_argument("the 32x32 A scale requires positive M and K");
    if(data == nullptr || scale == nullptr)
        throw std::invalid_argument("the 32x32 A scale requires data and scale buffers");

    int64_t const mBlocks = static_cast<int64_t>((m + 31) / 32);
    int64_t const kBlocks = static_cast<int64_t>((k + 31) / 32);

    // Generate with one scale per 32 K elements of every row, as for the 32x1 scale.
    std::vector<uint8_t> compactScale(m * kBlocks);
    generateMXInput(dataType,
                    HIP_R_8F_UE8M0,
                    data,
                    compactScale.data(),
                    k,
                    m,
                    k,
                    /*isTranspose=*/true,
                    32,
                    1,
                    /*isMatrixA=*/true,
                    MXScaleLayout::None,
                    initMethod,
                    /*min_val=*/-1.0f,
                    /*max_val=*/1.0f,
                    /*scaleInitMethod=*/"",
                    seedIndex,
                    /*returnReference=*/false);

    std::vector<uint8_t> const blockScale
        = collapseScalesToBlocks32x32(compactScale, static_cast<int64_t>(m), kBlocks);
    if(std::find(blockScale.begin(), blockScale.end(), 0xFF) != blockScale.end())
        throw std::runtime_error("the generator emitted a NaN E8M0 scale");
    std::vector<float> ref = requantizeA32x32(static_cast<uint8_t*>(data),
                                              static_cast<int64_t>(k),
                                              static_cast<int64_t>(m),
                                              compactScale,
                                              blockScale);

    // The device layout is [ceil(M / 32) row groups][k block] with the K blocks padded to a
    // multiple of 8 and interleaved within every group of 8.
    int64_t const paddedKBlocks = (kBlocks + 7) / 8 * 8;
    auto* const   deviceScale   = static_cast<uint8_t*>(scale);
    std::memset(deviceScale, 0x00, mBlocks * paddedKBlocks);
    for(int64_t r = 0; r < mBlocks; r++)
        for(int64_t kb = 0; kb < kBlocks; kb++)
            deviceScale[r * paddedKBlocks + mxScale32x32SwizzledKb(kb)]
                = blockScale[r * kBlocks + kb];
    return ref;
}

void restrideMXScaleBufferKFast(uint8_t* buffer,
                                size_t   compactFreeDim,
                                size_t   compactKBlocks,
                                size_t   paddedKBlocks,
                                size_t   elemBytes)
{
    if(compactKBlocks == paddedKBlocks || compactFreeDim == 0)
        return;
    size_t const compactRow = compactKBlocks * elemBytes;
    size_t const paddedRow  = paddedKBlocks * elemBytes;
    size_t const padTail    = paddedRow - compactRow;
    for(size_t f = compactFreeDim; f-- > 1;)
    {
        std::memmove(buffer + f * paddedRow, buffer + f * compactRow, compactRow);
        std::memset(buffer + f * paddedRow + compactRow, 0x00, padTail);
    }
    std::memset(buffer + compactRow, 0x00, padTail);
}

void applyMXScaleLayoutInPlace(uint8_t*      scale,
                               size_t        scaleElemCount,
                               MXScaleLayout scaleLayout,
                               size_t        slowDim,
                               size_t        fastDim,
                               size_t        mxBlock)
{
    if(scaleLayout == MXScaleLayout::None || scaleElemCount == 0)
        return;

    std::vector<uint8_t> scaleBytes(scale, scale + scaleElemCount);
    switch(scaleLayout)
    {
    case MXScaleLayout::GFX950:
        scaleBytes = DGen::preSwizzleScalesGFX950(scaleBytes, {slowDim, fastDim});
        break;
    case MXScaleLayout::GFX1250:
        if(mxBlock > 0)
            scaleBytes = DGen::preSwizzleScalesGFX1250(scaleBytes, slowDim, fastDim, mxBlock);
        break;
    case MXScaleLayout::Tile128x4:
        // The 128x4 shuffle needs K along the stored rows, which only generateData checks.
        throw std::runtime_error("MXScaleLayout::Tile128x4 is produced only by generateData");
    case MXScaleLayout::None:
        break;
    }
    std::memcpy(scale, scaleBytes.data(), scaleBytes.size() * sizeof(uint8_t));
}

MXScaleLayout mxScaleLayoutForArchName(std::string_view archName)
{
    if(archName.find("gfx950") != std::string_view::npos)
        return MXScaleLayout::GFX950;
    if(archName.find("gfx1250") != std::string_view::npos)
        return MXScaleLayout::GFX1250;
    return MXScaleLayout::None;
}

MXScaleLayout mxScaleLayoutForFormat(hipblaslt_scaling_format scalingFormat,
                                     std::string_view       archName)
{
    if(scalingFormat == hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT)
        return MXScaleLayout::GFX950;
    if(scalingFormat == hipblaslt_scaling_format::Block_32_UE8M0_128_4_EXT)
        return MXScaleLayout::Tile128x4;
    // The 32x32 A scales are built by generateMXInputA32x32, not swizzled here.
    if(scalingFormat == hipblaslt_scaling_format::Block_32x32_UE8M0_EXT)
        return MXScaleLayout::None;
    if(mxScaleLayoutForArchName(archName) == MXScaleLayout::GFX1250)
        return MXScaleLayout::GFX1250;
    return MXScaleLayout::None;
}
