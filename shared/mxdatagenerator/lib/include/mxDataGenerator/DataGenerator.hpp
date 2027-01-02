// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "dataTypeInfo.hpp"
#include "data_generation_utils.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <variant>
#include <algorithm>
#include <bitset>

// `<bit>` provides std::endian (C++20). Used by read_data_bits_le's
// little-endian static_assert. Guarded so this header still compiles
// against pre-C++20 toolchains that don't ship the header.
#if __has_include(<bit>)
#    include <bit>
#endif

#include <omp.h>

namespace DGen
{
    constexpr uint64_t ONE = 1;

    constexpr index_t SPRINKLE_BLOCK_MIN = 3;
    constexpr index_t SPRINKLE_BLOCK_MAX = 15;

    // Default PRNG seed shared by every DataGenerator backend (CPU and GPU)
    // so equivalent generates with no explicit setSeed produce reproducible
    // streams. Single source of truth - bumping this changes both backends.
    inline constexpr uint32_t kDefaultSeed = 1713573848u;

    //
    // Defining Data Initialization Modes
    //
    struct Bounded
    {
        std::string toString() const
        {
            return "Bounded";
        }
    };

    struct BoundedAlternatingSign
    {
        std::string toString() const
        {
            return "BoundedAlternatingSign";
        }
    };

    struct Unbounded
    {
        std::string toString() const
        {
            return "Unbounded";
        }
    };

    struct Identity
    {
        std::string toString() const
        {
            return "Identity";
        }
    };

    struct Ones
    {
        std::string toString() const
        {
            return "Ones";
        }
    };

    struct Zeros
    {
        std::string toString() const
        {
            return "Zeros";
        }
    };

    struct Sequential
    {
        std::string toString() const
        {
            return "Sequential";
        }
    };

    struct RowIndex
    {
        std::string toString() const
        {
            return "RowIndex";
        }
    };

    struct ColIndex
    {
        std::string toString() const
        {
            return "ColIndex";
        }
    };

    struct Checkerboard
    {
        std::string toString() const
        {
            return "Checkerboard";
        }
    };

    struct ScaledDiagonal
    {
        std::string toString() const
        {
            return "ScaledDiagonal";
        }
    };

    struct TrigonometricFromFloat
    {
        std::string toString() const
        {
            return "TrigonometricFromFloat";
        }
    };

    struct NormalFromFloat
    {
        double mean;
        double std_dev;

        std::string toString() const
        {
            return "NormalFromFloat(" + std::to_string(mean) + ", " + std::to_string(std_dev) + ")";
        }
    };

    // Constant-value fills: every element dequantizes to the named value
    // (scale=1.0). NaN/Inf are broadcast via setNaN/setInf, which routes
    // to the data byte for F8 E5M2 and to the scale byte for F4/F6.
    // Inf only exists for F8 E5M2; the generator throws otherwise.
    struct Twos
    {
        std::string toString() const
        {
            return "Twos";
        }
    };

    struct NegOnes
    {
        std::string toString() const
        {
            return "NegOnes";
        }
    };

    struct MaxVals
    {
        std::string toString() const
        {
            return "MaxVals";
        }
    };

    struct DenormMins
    {
        std::string toString() const
        {
            return "DenormMins";
        }
    };

    struct DenormMaxs
    {
        std::string toString() const
        {
            return "DenormMaxs";
        }
    };

    struct NaNs
    {
        std::string toString() const
        {
            return "NaNs";
        }
    };

    struct Infs
    {
        std::string toString() const
        {
            return "Infs";
        }
    };

    // Uniform-integer fill in [lo, hi], converted via satConvertToType (so
    // out-of-range values saturate). Caller picks the range because the
    // appropriate magnitude is data-type dependent.
    struct RandInt
    {
        int lo = -10;
        int hi = 10;

        std::string toString() const
        {
            return "RandInt(" + std::to_string(lo) + ", " + std::to_string(hi) + ")";
        }
    };

    // MAF1.0 block-scaled data, as ROCm/mblas-bench composes it from `--initialization
    // trig_float --scale_init constant --scale_factor_a/b 0.5`: every block scale is `scale`
    // rounded to the scale format (nearest even, saturating), and each element is
    // sin(idx) (cos(idx) with useCos) evaluated in double and rounded once to the element
    // format at a scale of one (nearest even, saturating, sign kept). The element code is
    // not divided by the scale, so the dequantized value is scale * code.
    // idx = indexOffset + sum_d coord[d] * indexStrides[d], where coord is the element's
    // coordinate in the sizes passed to generate() (in that order, not the stride-sorted
    // one). Empty indexStrides means dense with dimension 0 fastest: 1, sizes[0],
    // sizes[0] * sizes[1], ... Padding cells (strides larger than dense) are set to +0.
    // No RNG. Scaled DTYPEs only; min/max, clampToF32, includeNaN/Inf, forceDenorm and
    // scaleInitMode are ignored.
    struct Maf1_0
    {
        double               scale       = 0.5;
        bool                 useCos      = false;
        uint64_t             indexOffset = 0;
        std::vector<index_t> indexStrides;

        std::string toString() const
        {
            std::string s = std::string("Maf1_0(") + (useCos ? "cos" : "sin") + ", scale "
                            + std::to_string(scale) + ", offset " + std::to_string(indexOffset);
            if(!indexStrides.empty())
            {
                s += ", strides";
                for(const auto st : indexStrides)
                    s += " " + std::to_string(st);
            }
            return s + ")";
        }
    };

    // MAF2.0 block-scaled data, as ROCm/mblas-bench composes it from
    // `--scale_init pow2_binomial_<n>_<center> --mx_init uniform_native`:
    // each block scale is 2^(k - (n+1) + center) with k ~ Binomial(2n+1, 0.5),
    // rounded to the scale format with round-to-nearest-even and saturation;
    // each element is drawn uniformly from the type's finite encodings (both
    // zeros included, NaN/Inf excluded), independently of the scale.
    // With normalScale (`--scale_init normal_float_<mean>_<std>`, the E4M3/E5M3-scaled
    // FP4 rows), each block scale is |x| for x ~ N(scaleMean, scaleStdDev) drawn in double
    // and rounded once to the scale format (see maf2_0NormalScaleByte) instead.
    // With unitScaleNormalData (the X=1 rows, mblas `--mx_init normal_float_0_1
    // --scale_init constant`), every block scale is 1.0 and each element is N(0, 1) drawn in
    // double and rounded once to the element format (nearest even, saturating, sign kept), as
    // the non-scaled maf2_0 types are.
    // Scaled DTYPEs only; min/max, clampToF32, includeNaN/Inf, forceDenorm and
    // scaleInitMode are ignored.
    struct Maf2_0
    {
        int    n                   = 10;
        int    center              = 0;
        bool   normalScale         = false;
        double scaleMean           = 0.34375;
        double scaleStdDev         = 0.08;
        bool   unitScaleNormalData = false;

        std::string toString() const
        {
            if(unitScaleNormalData)
                return "Maf2_0(unit scale, N(0, 1))";
            if(normalScale)
                return "Maf2_0(normal " + std::to_string(scaleMean) + ", "
                       + std::to_string(scaleStdDev) + ")";
            return "Maf2_0(" + std::to_string(n) + ", " + std::to_string(center) + ")";
        }
    };

    // MAF2.1 block-scaled data: each element is x ~ U[dataMin, dataMax] drawn in double and
    // rounded once to the element format at a scale of one (nearest even, saturating, sign kept),
    // so the values are uniform and the encodings are not. Each block scale is drawn
    // independently of the data. E8M0 scales are 2^e with the integer e uniform over
    // [round(log2(max(scaleMin, smallest scale))), round(log2(scaleMax))] ([0, 1] gives
    // 2^-127 .. 2^0); the other scale formats take y ~ U[scaleMin, scaleMax] rounded to the
    // nearest finite scale (ties to even, saturating, so small draws can give a zero scale).
    // Scaled DTYPEs only; min/max, clampToF32, includeNaN/Inf, forceDenorm and scaleInitMode are
    // ignored.
    struct Maf2_1
    {
        double dataMin  = -1.0;
        double dataMax  = 1.0;
        double scaleMin = 0.0;
        double scaleMax = 1.0;

        std::string toString() const
        {
            return "Maf2_1(data U[" + std::to_string(dataMin) + ", " + std::to_string(dataMax)
                   + "], scale U[" + std::to_string(scaleMin) + ", " + std::to_string(scaleMax)
                   + "])";
        }
    };

    using DataInitMode = std::variant<Bounded,
                                      BoundedAlternatingSign,
                                      Unbounded,
                                      Identity,
                                      Ones,
                                      Zeros,
                                      Sequential,
                                      RowIndex,
                                      ColIndex,
                                      Checkerboard,
                                      ScaledDiagonal,
                                      TrigonometricFromFloat,
                                      NormalFromFloat,
                                      Twos,
                                      NegOnes,
                                      MaxVals,
                                      DenormMins,
                                      DenormMaxs,
                                      NaNs,
                                      Infs,
                                      RandInt,
                                      Maf1_0,
                                      Maf2_0,
                                      Maf2_1>;

    inline std::string toString(DataInitMode const& initMode)
    {
        return "DataInitMode("
               + std::visit([](const auto& mode) { return mode.toString(); }, initMode) + ")";
    }

    inline std::ostream& operator<<(std::ostream& s, DataInitMode const& initMode)
    {
        s << toString(initMode);
        return s;
    }

    inline bool dataInitModesEqual(DataInitMode const& a, DataInitMode const& b)
    {
        // toString prints six decimals (scaleMin 0 and 2^-30 both print 0.000000), so Maf2_1
        // compares its bounds numerically.
        auto const* x = std::get_if<Maf2_1>(&a);
        auto const* y = std::get_if<Maf2_1>(&b);
        if(x && y)
            return x->dataMin == y->dataMin && x->dataMax == y->dataMax
                   && x->scaleMin == y->scaleMin && x->scaleMax == y->scaleMax;
        return toString(a) == toString(b);
    }

    inline bool isRandomLikeDataInitMode(DataInitMode const& mode)
    {
        return std::holds_alternative<Bounded>(mode) || std::holds_alternative<BoundedAlternatingSign>(mode)
               || std::holds_alternative<Unbounded>(mode) || std::holds_alternative<NormalFromFloat>(mode)
               || std::holds_alternative<RandInt>(mode);
    }

    inline bool isConstantScaleInitMode(DataInitMode const& mode)
    {
        return std::holds_alternative<Ones>(mode) || std::holds_alternative<Zeros>(mode)
               || std::holds_alternative<Twos>(mode) || std::holds_alternative<MaxVals>(mode)
               || std::holds_alternative<NaNs>(mode) || std::holds_alternative<Infs>(mode);
    }

    // Phase 1: random-like data init + constant scale init (e.g. Bounded + Ones).
    inline bool canDecoupleScaleInit(DataInitMode const& dataMode, DataInitMode const& scaleMode)
    {
        if(dataInitModesEqual(dataMode, scaleMode))
            return true;
        return isRandomLikeDataInitMode(dataMode) && isConstantScaleInitMode(scaleMode);
    }

    enum DataScaling
    {
        Mean
        // ...
    };

    struct DataGeneratorOptions
    {
        bool clampToF32  = false;
        bool includeInf  = false;
        bool includeNaN  = false;
        bool forceDenorm = true;

        DataInitMode initMode = Bounded{};

        // When set and different from initMode, scale bytes are filled from this
        // mode and data blocks are re-quantized (random-like data + constant scale).
        std::optional<DataInitMode> scaleInitMode;

        double min = -1.0;
        double max = 1.0;

        DataScaling scaling      = DataScaling::Mean;
        index_t     blockScaling = 1;
    };

    // MX scale-block indexing along the stride-1 (contiguous) dimension.
    struct ScaleBlockLayout
    {
        index_t contiguousDim = 0;
        index_t blockSize     = 1;

        index_t scaleBlocksPerRow() const
        {
            return (contiguousDim + blockSize - 1) / blockSize;
        }

        index_t numScaleBlocks(index_t arraySize) const
        {
            // Fallback when contiguousDim is unset (defensive; callers may misbehave).
            if(contiguousDim <= 0)
                return (arraySize + blockSize - 1) / blockSize;
            const index_t numRows = arraySize / contiguousDim;
            return scaleBlocksPerRow() * numRows;
        }

        index_t scaleBlockElementCount(index_t scale_i) const
        {
            const index_t blocksPerRow = scaleBlocksPerRow();
            const index_t blockInRow   = scale_i % blocksPerRow;
            const index_t tail         = contiguousDim - blockInRow * blockSize;
            return std::min(blockSize, tail);
        }

        index_t dataIndex(index_t scale_i, index_t block_i) const
        {
            const index_t blocksPerRow = scaleBlocksPerRow();
            const index_t row          = scale_i / blocksPerRow;
            const index_t blockInRow   = scale_i % blocksPerRow;
            return row * contiguousDim + blockInRow * blockSize + block_i;
        }

        index_t scaleIndexForData(index_t data_i) const
        {
            // Fallback treats the buffer as one contiguous row (ceil block count).
            if(contiguousDim <= 0)
                return data_i / blockSize;
            const index_t row          = data_i / contiguousDim;
            const index_t pos          = data_i % contiguousDim;
            const index_t blocksPerRow = scaleBlocksPerRow();
            return row * blocksPerRow + pos / blockSize;
        }
    };

    template <typename DTYPE>
    class DataGenerator
    {
    public:
        DataGenerator() = default;

        using Generator = std::mt19937;
        // generate internal byte buffers/
        DataGenerator& generate(std::vector<index_t>        size,
                                std::vector<index_t>        stride,
                                DataGeneratorOptions const& options);

        // get packed data byte buffer.
        std::vector<uint8_t> getDataBytes() const;

        // get packed scale byte buffer.
        std::vector<uint8_t> getScaleBytes() const;

        // set rng seed
        void setSeed(uint32_t seed);

        // get reference double vector.
        std::vector<double> getReferenceDouble() const; // Hopefully won't overflow to NaN/Inf

        // get reference float double vector.
        std::vector<float> getReferenceFloat() const; // Might overflow to NaN/Inf

        // Layout helpers (contiguous dim set by generate()).
        index_t scaleIndexForData(index_t data_i) const
        {
            return layout().scaleIndexForData(data_i);
        }

        index_t dataIndex(index_t scale_i, index_t block_i) const
        {
            return layout().dataIndex(scale_i, block_i);
        }

        // Elements of scale block scale_i within the returned data (a Maf2_1 block that runs into
        // the internal padding is cut at the end of getDataBytes()).
        index_t scaleBlockElementCount(index_t scale_i) const
        {
            const index_t count = layout().scaleBlockElementCount(scale_i);
            const index_t first = layout().dataIndex(scale_i, 0);
            if(first >= m_returnedArraySize)
                return 0;
            return std::min(count, m_returnedArraySize - first);
        }

        // The scales getScaleBytes() returns (Maf2_1 padding excluded).
        index_t numScaleBlocks() const
        {
            if constexpr(isScaled<DTYPE>())
                return m_returnedScaleSize;
            return layout().numScaleBlocks(m_dataDesc.array_size);
        }

    private:
        ScaleBlockLayout layout() const
        {
            return {m_contiguousDim, blockSize()};
        }

        index_t blockSize() const
        {
            return isScaled<DTYPE>() ? m_options.blockScaling : 1;
        }
        DataGeneratorOptions m_options;

        uint32_t               m_seed = kDefaultSeed;
        std::vector<Generator> m_gen;
        const int              m_num_threads = std::min(32, omp_get_max_threads());

        struct BufferDesc
        {
            index_t array_size  = 0;
            index_t bit_size    = 0;
            index_t byte_size   = 0;
            index_t buffer_size = 0;
        };

        BufferDesc m_dataDesc;
        BufferDesc m_scaleDesc;

        // Elements the getters return: the largest stride times its size, and the scales those
        // elements use. Maf2_1 may pad m_dataDesc.array_size past it to a whole number of runs
        // (and m_scaleDesc.array_size with it); the padding stays internal.
        index_t m_returnedArraySize = 0;
        index_t m_returnedScaleSize = 0;

        // The first `count` elements of `src` (described by `desc`), packed.
        static std::vector<uint8_t>
            packPrefix(BufferDesc desc, const std::vector<uint8_t>& src, index_t count);

        std::vector<uint8_t> m_dataBytes;
        std::vector<uint8_t> m_scaleBytes;

        // Contiguous dimension (sorted_size[0], stride 1) for partial tail scale blocks.
        index_t m_contiguousDim = 0;

        // Original dimension of each stride-sorted dimension (sorted_size[i] = size[m_perm[i]]).
        std::vector<index_t> m_perm;

        index_t numScaleBlocks(index_t block_size) const
        {
            return ScaleBlockLayout{m_contiguousDim, block_size}.numScaleBlocks(m_dataDesc.array_size);
        }

        index_t scaleBlockElementCount(index_t scale_i, index_t block_size) const
        {
            return ScaleBlockLayout{m_contiguousDim, block_size}.scaleBlockElementCount(scale_i);
        }

        index_t dataIndex(index_t scale_i, index_t block_i, index_t block_size) const
        {
            return ScaleBlockLayout{m_contiguousDim, block_size}.dataIndex(scale_i, block_i);
        }

        index_t scaleIndexForData(index_t data_i, index_t block_size) const
        {
            return ScaleBlockLayout{m_contiguousDim, block_size}.scaleIndexForData(data_i);
        }

        static std::vector<uint8_t> packArray(BufferDesc in_desc, const std::vector<uint8_t>& src);

        void dispatch_generate_data(const std::vector<index_t>& size,
                                    const std::vector<index_t>& stride);

        void generate_data_bounded(const std::vector<index_t>& size);
        void generate_data_bounded_alternating_sign(const std::vector<index_t>& size);
        void generate_data_unbounded(const std::vector<index_t>& size);
        void generate_data_identity(const std::vector<index_t>& size,
                                    const std::vector<index_t>& stride);
        void generate_data_ones();
        void generate_data_sequential(const std::vector<index_t>& size,
                                      const std::vector<index_t>& stride);
        void generate_data_row_index(const std::vector<index_t>& size,
                                     const std::vector<index_t>& stride);
        void generate_data_col_index(const std::vector<index_t>& size,
                                     const std::vector<index_t>& stride);
        void generate_data_checkerboard(const std::vector<index_t>& size,
                                        const std::vector<index_t>& stride);
        void generate_data_scaled_diagonal(const std::vector<index_t>& size,
                                           const std::vector<index_t>& stride);
        void generate_data_trigonometric_from_float(const std::vector<index_t>& size);
        void generate_data_normal_from_float(const std::vector<index_t>& size,
                                             const float                 mean,
                                             const float                 std_dev);

        // Broadcasts the low `m_dataDesc.byte_size` bytes of `bits` to every
        // element with a neutral 1.0 scale. uint64_t fits every supported DTYPE.
        void generate_data_constant_bits(uint64_t bits);
        void generate_data_twos();
        void generate_data_neg_ones();
        void generate_data_max_vals();
        void generate_data_denorm_mins();
        void generate_data_denorm_maxs();
        void generate_data_nans();
        void generate_data_infs();

        void generate_data_rand_int(int lo, int hi);
        void generate_data_maf1_0(Maf1_0 const&               mode,
                                  const std::vector<index_t>& size,
                                  const std::vector<index_t>& stride);
        void generate_data_maf2_0(Maf2_0 const& mode);
        void generate_data_maf2_1(Maf2_1 const& mode);

        uint32_t scale_block_mean(const std::vector<uint32_t>& scales,
                                  std::vector<uint64_t>&       data,
                                  index_t                      block_size);
        uint32_t dispatch_scale_block(const std::vector<uint32_t>& scales,
                                      std::vector<uint64_t>&       data,
                                      index_t                      block_size);

        void post_sprinkle(const std::vector<index_t>& size, int32_t unbiased_min_exp);

        void setGenerator(int numThreads);

        void fillScaleTemplateBytes(DataInitMode const& scaleMode, std::vector<uint8_t>& s_template);

        void apply_decoupled_scale_init(DataInitMode const& scaleMode);
    };

    // Helpers for easy visiting of DataInitMode
    template <class... Ts>
    struct overload : Ts...
    {
        using Ts::operator()...;
    };

    template <class... Ts>
    overload(Ts...) -> overload<Ts...>;

    template <typename DTYPE>
    inline constexpr bool hasFullRangeScale()
    {
        if constexpr(isScaled<DTYPE>())
            return DTYPE::scaleInfo.mantissaBits > 0;
        else
            return false;
    }

    template <typename DTYPE>
    using scale_info_t = std::remove_cv_t<decltype(DTYPE::scaleInfo)>;

    template <typename DTYPE>
    inline std::vector<uint8_t> enumerateDataBytesForScale(uint8_t scale,
                                                           double  min,
                                                           double  max,
                                                           bool    requireNonzero,
                                                           bool    requireSign = false,
                                                           bool    negative    = false)
    {
        const auto dataBits = DTYPE::dataInfo.signBits + DTYPE::dataInfo.exponentBits
                              + DTYPE::dataInfo.mantissaBits;
        const uint64_t maxData = (ONE << dataBits) - 1;

        std::vector<uint8_t> candidates;
        for(uint64_t raw = 0; raw <= maxData; raw++)
        {
            const auto data  = static_cast<uint8_t>(raw);
            const auto value = toDouble<DTYPE>(&scale, &data, 0, 0);
            if(!std::isfinite(value))
                continue;
            if(requireNonzero && value == 0.0)
                continue;
            if(requireSign && value != 0.0 && std::signbit(value) != negative)
                continue;
            if(value >= min && value <= max)
                candidates.push_back(data);
        }

        return candidates;
    }

    // Binomial(trials, 0.5) as the number of set bits in `trials` fair random
    // bits (mblas-bench `binomial_half`): one engine draw per 32 trials.
    inline int binomialHalf(std::mt19937& gen, int trials)
    {
        int count = 0;
        for(; trials >= 32; trials -= 32)
            count += static_cast<int>(std::bitset<32>(gen()).count());
        if(trials > 0)
            count += static_cast<int>(
                std::bitset<32>(gen() & ((uint32_t(1) << trials) - 1u)).count());
        return count;
    }

    // Finite scale values of DTYPE in ascending order with their bytes, for
    // round-to-nearest lookups.
    template <typename DTYPE>
    inline std::vector<std::pair<double, uint8_t>> sortedFiniteScales()
    {
        using scaleInfo = scale_info_t<DTYPE>;
        std::vector<std::pair<double, uint8_t>> table;
        for(const auto byte : enumerateFiniteScaleBytes<scaleInfo>())
            table.emplace_back(getScaleValue<scaleInfo>(byte), byte);
        std::sort(table.begin(), table.end());
        return table;
    }

    // The scale byte nearest to `value` >= 0 (ties to the even encoding); values
    // beyond the largest finite scale saturate to it.
    inline uint8_t nearestScaleByteRne(std::vector<std::pair<double, uint8_t>> const& table,
                                       double                                         value)
    {
        auto hi = std::lower_bound(
            table.begin(), table.end(), value, [](auto const& a, double v) { return a.first < v; });
        if(hi == table.end())
            return table.back().second;
        if(hi == table.begin() || hi->first == value)
            return hi->second;
        auto         lo  = std::prev(hi);
        double const dLo = value - lo->first;
        double const dHi = hi->first - value;
        if(dLo != dHi)
            return dLo < dHi ? lo->second : hi->second;
        return (lo->second & 1) ? hi->second : lo->second;
    }

    // Scale byte for each Maf2_0 binomial outcome k = 0..2n+1: 2^(k - (n+1) + center)
    // rounded to the nearest finite scale value (ties to the even encoding), so
    // values beyond the format's range saturate. E8M0 is exact for exponents in
    // [-127, 127]; E4M3 maps 2^-10 and below to zero and 2^9 and above to 448.
    template <typename DTYPE>
    inline std::vector<uint8_t> maf2_0ScaleBytes(int n, int center)
    {
        static_assert(isScaled<DTYPE>(), "Maf2_0 needs a block-scaled data type");
        const auto           scales = sortedFiniteScales<DTYPE>();
        const int            trials = 2 * n + 1;
        std::vector<uint8_t> table(trials + 1);
        for(int k = 0; k <= trials; k++)
        {
            // In 64 bits so an extreme center cannot overflow; any exponent beyond +-2000 already
            // saturates (2^2000 is +inf, 2^-2000 is 0 in double).
            const int64_t e
                = std::clamp<int64_t>(int64_t(k) - (int64_t(n) + 1) + int64_t(center), -2000, 2000);
            table[k] = nearestScaleByteRne(scales, std::ldexp(1.0, static_cast<int>(e)));
        }
        return table;
    }

    // Scale byte for a Maf2_0 normal draw x, as mblas-bench converts its float
    // scales: the sign is dropped, then E8M0 takes the nearest power of two
    // (`float_to_ue8m0`: midpoint 1.5 * 2^e, ties to the even biased exponent,
    // saturating at 0xFE, below 2^-126 -> 0x00) and the other formats round to
    // the nearest finite value with ties to even and saturation.
    template <typename DTYPE>
    inline uint8_t maf2_0NormalScaleByte(double                                         x,
                                         std::vector<std::pair<double, uint8_t>> const& scales)
    {
        const double a = std::abs(x);
        if constexpr(scale_info_t<DTYPE>::mantissaBits == 0)
        {
            if(!(a >= std::ldexp(1.0, -126)))
                return 0x00;
            // At or above 2^127 (infinity included) the result saturates; frexp's exponent is
            // unspecified for infinity.
            if(a >= std::ldexp(1.0, 127))
                return 0xFE;
            int          e;
            const double m      = 2.0 * std::frexp(a, &e); // a = m * 2^(e-1), m in [1, 2)
            int          biased = e - 1 + 127;
            if(m > 1.5 || (m == 1.5 && (biased & 1)))
                biased++;
            return static_cast<uint8_t>(std::min(biased, 0xFE));
        }
        else
        {
            return nearestScaleByteRne(scales, a);
        }
    }

    // Checks a Maf2_1 layout before generate() allocates the buffers; size and stride are sorted
    // by stride (dimension 0 is the contiguous one, stride 1). Maf2_1 draws each scale block's
    // elements in memory order, with the blocks tiling memory in runs of the contiguous
    // dimension. Returns the data buffer size in elements: the largest stride times its size,
    // rounded up to a whole number of runs, so that every element has a scale (sizes {32, 3},
    // strides {1, 48}, block 16: 144 elements are 4.5 runs, so the buffer gets 160 and the scales
    // 10). The padding stays internal: getDataBytes and getReferenceFloat still return 144
    // elements, and getScaleBytes the 9 scales they use.
    // Throws std::invalid_argument when
    // - that buffer size, or the last element's offset (sum of (size - 1) * stride), overflows;
    // - the strides are not nested: a dimension larger than one has a stride no larger than the
    //   last offset of the dimensions below it, so two elements would share an offset (sizes
    //   {32, 4, 2}, strides {1, 16, 128}) or the buffer would miss the last element (sizes
    //   {6, 3, 2}, strides {1, 12, 18}: offset 47 in a 36-element buffer);
    // - a row would start partway through a scale block (sizes {6, 6}, strides {1, 7}, block 2:
    //   offsets 7 and 8, one logical block, would get different scales). When the contiguous
    //   dimension is a multiple of the block size, the blocks lie at multiples of the block size
    //   in memory, so every other stride of a dimension larger than one must be a multiple of
    //   the block size (sizes {32, 32}, strides {1, 48}, block 16 is accepted); otherwise each
    //   run ends in a partial block and the strides must be multiples of the contiguous
    //   dimension.
    inline index_t maf2_1CheckLayout(const std::vector<index_t>& size,
                                     const std::vector<index_t>& stride,
                                     index_t                     blockSize)
    {
        auto fail = [](const char* what) {
            throw std::invalid_argument(std::string("Maf2_1 layout: ") + what);
        };
        index_t last = 0;
        for(size_t d = 0; d < size.size(); d++)
        {
            if(size[d] > 1 && d > 0 && stride[d] <= last)
                fail("the strides are not nested: a stride does not clear the dimensions below it");
            index_t step = 0;
            if(__builtin_mul_overflow(size[d] - 1, stride[d], &step)
               || __builtin_add_overflow(last, step, &last))
                fail("the offset of the last element overflows");
        }
        index_t buffer = 0;
        if(__builtin_mul_overflow(stride.back(), size.back(), &buffer))
            fail("the buffer size overflows");
        // The nesting check above skips size-1 dimensions, so a trailing one (sizes {32, 4, 1},
        // strides {1, 32, 64}: offset 127 in a 64-element buffer) is caught only here.
        if(last >= buffer)
            fail("the buffer (largest stride times its size) does not reach the last element");
        const index_t run    = size[0];
        const index_t rem    = buffer % run;
        index_t       padded = buffer;
        if(rem != 0 && __builtin_add_overflow(buffer, run - rem, &padded))
            fail("the buffer size overflows");
        const bool    wholeBlocks = run % blockSize == 0;
        const index_t align       = wholeBlocks ? blockSize : run;
        for(size_t d = 1; d < size.size(); d++)
        {
            if(size[d] > 1 && stride[d] % align != 0)
                fail(wholeBlocks ? "each stride other than the contiguous one must be a multiple "
                                   "of the block size"
                                 : "each stride other than the contiguous one must be a multiple "
                                   "of the contiguous dimension (which is not a multiple of the "
                                   "block size)");
        }
        return padded;
    }

    // x rounded to the nearest integer, ties to even, whatever the caller's rounding mode
    // (std::nearbyint follows it: under FE_UPWARD it moved the Maf2_1 scale range by one).
    // x - floor(x) is exact except for x in (-0.5, 0), where it is at least 0.5 in every mode
    // and rounds up either way. |x| < 2^31. The log2 that feeds it may still differ by an ulp
    // between modes, which matters only within an ulp of a tie.
    inline int maf2_1RoundHalfEven(double x)
    {
        const double e  = std::floor(x);
        const double r  = x - e;
        const bool   up = r > 0.5 || (r == 0.5 && std::fmod(e, 2.0) != 0.0);
        return static_cast<int>(up ? e + 1.0 : e);
    }

    // Scale bytes a Maf2_1 power-of-two (E8M0) scale is drawn from, uniformly: 2^e for every
    // integer e from round(log2(max(lo, smallest scale))) to round(log2(hi)), clamped to the
    // format's exponents ([0, 1] gives 2^-127 .. 2^0 for E8M0). `scales` is
    // sortedFiniteScales<DTYPE>() of a power-of-two scale format; tables holding a zero scale
    // (UE4M3, UE5M3) are refused.
    inline std::vector<uint8_t> maf2_1PowerOfTwoScaleBytes(
        double lo, double hi, std::vector<std::pair<double, uint8_t>> const& scales)
    {
        if(scales.empty() || !(scales.front().first > 0.0))
            throw std::invalid_argument("maf2_1PowerOfTwoScaleBytes: needs a power-of-two scale "
                                        "table with no zero scale");
        const int formatMin = static_cast<int>(std::log2(scales.front().first));
        const int formatMax = static_cast<int>(std::log2(scales.back().first));
        auto      exponent  = [&](double v) {
            return std::clamp(maf2_1RoundHalfEven(std::log2(v)), formatMin, formatMax);
        };
        const int            eMin = exponent(std::max(lo, scales.front().first));
        const int            eMax = std::max(eMin, exponent(hi));
        std::vector<uint8_t> table;
        for(int e = eMin; e <= eMax; e++)
            table.push_back(nearestScaleByteRne(scales, std::ldexp(1.0, e)));
        return table;
    }

    // Non-negative finite element encodings of DTYPE under a scale of one, as (value, code)
    // in ascending value order, and the element's sign bit.
    template <typename DTYPE>
    inline std::vector<std::pair<double, uint8_t>> sortedNonNegativeCodes(uint8_t scaleOne,
                                                                          uint8_t signBit)
    {
        const auto bits = DTYPE::dataInfo.signBits + DTYPE::dataInfo.exponentBits
                          + DTYPE::dataInfo.mantissaBits;
        std::vector<std::pair<double, uint8_t>> table;
        for(uint32_t raw = 0; raw < (1u << bits); raw++)
        {
            const auto   code  = static_cast<uint8_t>(raw);
            const double value = toDouble<DTYPE>(&scaleOne, &code, 0, 0);
            if((code & signBit) == 0 && std::isfinite(value))
                table.emplace_back(value, code);
        }
        std::sort(table.begin(), table.end());
        return table;
    }

    // Element code of x under a scale of one: nearest finite magnitude (ties to the even
    // encoding, saturating at the largest), with x's sign (so -0.1 gives -0 where it exists).
    inline uint8_t maf2_0ElementCode(double                                         x,
                                     std::vector<std::pair<double, uint8_t>> const& magnitudes,
                                     uint8_t                                        signBit)
    {
        const uint8_t code = nearestScaleByteRne(magnitudes, std::abs(x));
        return std::signbit(x) ? static_cast<uint8_t>(code | signBit) : code;
    }

    template <typename DTYPE>
    inline void DataGenerator<DTYPE>::dispatch_generate_data(const std::vector<index_t>& size,
                                                             const std::vector<index_t>& stride)
    {
        std::visit(overload{[&](const Bounded&) { generate_data_bounded(size); },
                            [&](const BoundedAlternatingSign&) {
                                generate_data_bounded_alternating_sign(size);
                            },
                            [&](const Unbounded&) { generate_data_unbounded(size); },
                            [&](const Identity&) { generate_data_identity(size, stride); },
                            [&](const Ones&) { generate_data_ones(); },
                            [&](const Zeros&) {},
                            [&](const Sequential&) { generate_data_sequential(size, stride); },
                            [&](const RowIndex&) { generate_data_row_index(size, stride); },
                            [&](const ColIndex&) { generate_data_col_index(size, stride); },
                            [&](const Checkerboard&) { generate_data_checkerboard(size, stride); },
                            [&](const ScaledDiagonal&) {
                                generate_data_scaled_diagonal(size, stride);
                            },
                            [&](const TrigonometricFromFloat&) {
                                generate_data_trigonometric_from_float(size);
                            },
                            [&](const NormalFromFloat& n) {
                                generate_data_normal_from_float(size, n.mean, n.std_dev);
                            },
                            [&](const Twos&) { generate_data_twos(); },
                            [&](const NegOnes&) { generate_data_neg_ones(); },
                            [&](const MaxVals&) { generate_data_max_vals(); },
                            [&](const DenormMins&) { generate_data_denorm_mins(); },
                            [&](const DenormMaxs&) { generate_data_denorm_maxs(); },
                            [&](const NaNs&) { generate_data_nans(); },
                            [&](const Infs&) { generate_data_infs(); },
                            [&](const RandInt& r) { generate_data_rand_int(r.lo, r.hi); },
                            [&](const Maf1_0& m) { generate_data_maf1_0(m, size, stride); },
                            [&](const Maf2_0& m) { generate_data_maf2_0(m); },
                            [&](const Maf2_1& m) { generate_data_maf2_1(m); }},
                   m_options.initMode);
    }

    template <typename DTYPE>
    inline void DataGenerator<DTYPE>::setSeed(uint32_t seed)
    {
        m_seed = seed;
    }

    template <typename DTYPE>
    inline DataGenerator<DTYPE>& DataGenerator<DTYPE>::generate(std::vector<index_t>        size,
                                                                std::vector<index_t>        stride,
                                                                DataGeneratorOptions const& options)
    {
        if(size.size() != stride.size())
            throw std::invalid_argument(
                "Invalid dimensions: size and stride vectors must have the same size.");
        if(size.size() == 0)
            throw std::invalid_argument(
                "Invalid dimensions: size and stride vectors must have size greater than 0.");

        m_options = options;

        // reorder sizes & strides from least to greatest stride
        const auto           n_size = size.size();
        std::vector<index_t> perm(n_size);
        std::vector<index_t> sorted_size(n_size);
        std::vector<index_t> sorted_stride(n_size);

        std::iota(perm.begin(), perm.end(), 0);
        std::sort(perm.begin(), perm.end(), [&](auto a, auto b) { return stride[a] < stride[b]; });

        for(index_t i = 0; i < n_size; i++)
        {
            sorted_size[i]   = size[perm[i]];
            sorted_stride[i] = stride[perm[i]];

            if(sorted_size[i] <= 0)
                throw std::invalid_argument(
                    "Invalid dimensions: dimension sizes must be greater than 0.");
            if(sorted_stride[i] <= 0)
                throw std::invalid_argument(
                    "Invalid dimensions: dimension strides must be greater than 0.");
        }

        if(sorted_stride[0] != 1)
            throw std::invalid_argument("Invalid dimensions: the smallest stride must be 1.");

        m_contiguousDim = sorted_size[0];
        m_perm          = perm;

        // find array sizes (unpacked)
        m_dataDesc.array_size = sorted_stride[n_size - 1] * sorted_size[n_size - 1];
        m_dataDesc.bit_size   = getDataSignBits<DTYPE>() + getDataExponentBits<DTYPE>()
                              + getDataMantissaBits<DTYPE>();
        m_dataDesc.byte_size   = (m_dataDesc.bit_size + 7) / 8;
        m_dataDesc.buffer_size = m_dataDesc.byte_size * m_dataDesc.array_size;

        const index_t returnedArraySize = m_dataDesc.array_size;

        m_scaleDesc = {0, 0, 0, 0};
        if constexpr(isScaled<DTYPE>())
        {
            // block size must be g.t. 0 if type is scaled.
            if(options.blockScaling <= 0)
            {
                throw std::invalid_argument("Invalid block scaling: block size must be greater "
                                            "than 0 for this data type.");
            }
            // Before anything is allocated.
            if(std::holds_alternative<Maf2_1>(options.initMode))
            {
                m_dataDesc.array_size
                    = maf2_1CheckLayout(sorted_size, sorted_stride, options.blockScaling);
                m_dataDesc.buffer_size = m_dataDesc.byte_size * m_dataDesc.array_size;
            }
            m_scaleDesc.array_size = numScaleBlocks(options.blockScaling);
            m_scaleDesc.bit_size   = getScaleSignBits<DTYPE>() + getScaleExponentBits<DTYPE>()
                                   + getScaleMantissaBits<DTYPE>();
            m_scaleDesc.byte_size   = (m_scaleDesc.bit_size + 7) / 8;
            m_scaleDesc.buffer_size = m_scaleDesc.byte_size * m_scaleDesc.array_size;
        }

        // Every check has passed.
        m_returnedArraySize = returnedArraySize;
        m_returnedScaleSize = m_scaleDesc.array_size;
        if(isScaled<DTYPE>() && returnedArraySize < m_dataDesc.array_size)
            m_returnedScaleSize
                = scaleIndexForData(returnedArraySize - 1, options.blockScaling) + 1;

        // resize byte array
        m_dataBytes.resize(m_dataDesc.buffer_size, 0x00);
        m_scaleBytes.resize(m_scaleDesc.buffer_size, 0x00);

        // set seed to each generator
        setGenerator(m_num_threads);

        dispatch_generate_data(sorted_size, sorted_stride);

        DataInitMode const effectiveScaleMode
            = m_options.scaleInitMode.value_or(m_options.initMode);
        if constexpr(isScaled<DTYPE>())
        {
            if(!dataInitModesEqual(effectiveScaleMode, m_options.initMode)
               && canDecoupleScaleInit(m_options.initMode, effectiveScaleMode))
            {
                apply_decoupled_scale_init(effectiveScaleMode);
            }
        }

        return *this;
    }

    template <typename DTYPE>
    void DataGenerator<DTYPE>::fillScaleTemplateBytes(DataInitMode const& scaleMode,
                                                    std::vector<uint8_t>& s_template)
    {
        std::vector<uint8_t> d_dummy(m_dataDesc.byte_size, 0x00);
        std::fill(s_template.begin(), s_template.end(), 0x00);

        auto setScaleFromValue = [&](double value) {
            if constexpr(isScaled<DTYPE>())
            {
                using scaleInfo = scale_info_t<DTYPE>;
                if constexpr(hasFullRangeScale<DTYPE>())
                {
                    const auto scale_candidates = enumerateFiniteNonzeroScaleBytes<scaleInfo>();
                    s_template[0] = nearestFiniteScaleByte<scaleInfo>(
                        std::abs(value), scale_candidates);
                }
                else
                {
                    const int exp = static_cast<int>(std::round(std::log2(std::abs(value))));
                    s_template[0] = static_cast<uint8_t>(exp + getScaleBias<DTYPE>());
                }
            }
        };

        std::visit(overload{[&](const Ones&) {
                                setOne<DTYPE>(s_template.data(),
                                              d_dummy.data(),
                                              0,
                                              0,
                                              m_options.forceDenorm);
                            },
                            [&](const Zeros&) {},
                            [&](const Twos&) { setScaleFromValue(2.0); },
                            [&](const NegOnes&) { setScaleFromValue(1.0); },
                            [&](const MaxVals&) {
                                if constexpr(isScaled<DTYPE>())
                                {
                                    using scaleInfo = scale_info_t<DTYPE>;
                                    const auto scale_candidates
                                        = enumerateFiniteNonzeroScaleBytes<scaleInfo>();
                                    if(!scale_candidates.empty())
                                    {
                                        s_template[0] = *std::max_element(
                                            scale_candidates.begin(),
                                            scale_candidates.end(),
                                            [](uint8_t a, uint8_t b) {
                                                return getScaleValue<scaleInfo>(a)
                                                       < getScaleValue<scaleInfo>(b);
                                            });
                                    }
                                }
                            },
                            [&](const DenormMins&) { setScaleFromValue(1.0); },
                            [&](const DenormMaxs&) { setScaleFromValue(1.0); },
                            [&](const NaNs&) {
                                setNaN<DTYPE>(
                                    s_template.data(), d_dummy.data(), 0, 0);
                            },
                            [&](const Infs&) {
                                if constexpr(DTYPE::dataInfo.hasInf)
                                {
                                    setOne<DTYPE>(s_template.data(),
                                                  d_dummy.data(),
                                                  0,
                                                  0,
                                                  /*subNormal=*/false);
                                    setInf<DTYPE>(
                                        s_template.data(), d_dummy.data(), 0, 0);
                                }
                            },
                            [&](const auto&) {
                                throw std::invalid_argument(
                                    "DataGenerator::fillScaleTemplateBytes: unsupported "
                                    "scale init mode for decoupled generation");
                            }},
                   scaleMode);
    }

    template <typename DTYPE>
    void DataGenerator<DTYPE>::apply_decoupled_scale_init(DataInitMode const& scaleMode)
    {
        const auto           refFloats  = getReferenceFloat();
        const index_t        block_size = m_options.blockScaling;
        std::vector<uint8_t> s_template(m_scaleDesc.byte_size, 0x00);
        fillScaleTemplateBytes(scaleMode, s_template);

        using scaleInfo = scale_info_t<DTYPE>;
        const double scaleValue = getScaleValue<scaleInfo>(s_template[0]);
        const bool   scaleIsNan = std::isnan(scaleValue);

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t scale_i = 0; scale_i < m_scaleDesc.array_size; scale_i++)
        {
            std::memcpy(&m_scaleBytes[scale_i * m_scaleDesc.byte_size],
                        s_template.data(),
                        m_scaleDesc.byte_size);

            for(index_t block_i = 0; block_i < scaleBlockElementCount(scale_i, block_size); block_i++)
            {
                const index_t data_i = dataIndex(scale_i, block_i, block_size);
                const float   ref    = refFloats[static_cast<size_t>(data_i)];

                if(scaleIsNan || std::isnan(ref))
                {
                    setNaN<DTYPE>(
                        m_scaleBytes.data(), m_dataBytes.data(), scale_i, data_i);
                }
                else if(std::isinf(ref))
                {
                    if constexpr(DTYPE::dataInfo.hasInf)
                        setInf<DTYPE>(
                            m_scaleBytes.data(), m_dataBytes.data(), scale_i, data_i);
                }
                else if(ref == 0.0f || scaleValue == 0.0)
                {
                    setZero<DTYPE>(
                        m_scaleBytes.data(), m_dataBytes.data(), scale_i, data_i);
                }
                else
                {
                    const uint64_t result = satConvertToType<DTYPE>(
                        ref / static_cast<float>(scaleValue));
                    std::memcpy(&m_dataBytes[data_i * m_dataDesc.byte_size],
                                &result,
                                m_dataDesc.byte_size);
                }
            }
        }
    }

    template <typename DTYPE>
    std::vector<uint8_t> DataGenerator<DTYPE>::getDataBytes() const
    {
        return packPrefix(m_dataDesc, m_dataBytes, m_returnedArraySize);
    }

    template <typename DTYPE>
    std::vector<uint8_t> DataGenerator<DTYPE>::packPrefix(BufferDesc                  desc,
                                                          const std::vector<uint8_t>& src,
                                                          index_t                     count)
    {
        if(count == desc.array_size)
            return DataGenerator::packArray(desc, src);
        desc.array_size  = count;
        desc.buffer_size = desc.byte_size * count;
        return DataGenerator::packArray(
            desc,
            std::vector<uint8_t>(src.begin(),
                                 src.begin() + static_cast<std::ptrdiff_t>(desc.buffer_size)));
    }

    template <typename DTYPE>
    std::vector<uint8_t> DataGenerator<DTYPE>::getScaleBytes() const
    {
        return packPrefix(m_scaleDesc, m_scaleBytes, m_returnedScaleSize);
    }

    template <typename DTYPE>
    std::vector<double> DataGenerator<DTYPE>::getReferenceDouble() const
    {
        std::vector<double> ret(m_returnedArraySize);

        const auto block_size = (isScaled<DTYPE>() ? m_options.blockScaling : 1);

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t i = 0; i < m_returnedArraySize; i++)
        {
            const auto scale_idx = scaleIndexForData(i, block_size);
            ret[i] = toDouble<DTYPE>(m_scaleBytes.data(), m_dataBytes.data(), scale_idx, i);
        }

        return ret;
    }

    template <typename DTYPE>
    std::vector<float> DataGenerator<DTYPE>::getReferenceFloat() const
    {
        std::vector<float> ret(m_returnedArraySize);

        const auto block_size = (isScaled<DTYPE>() ? m_options.blockScaling : 1);

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t i = 0; i < m_returnedArraySize; i++)
        {
            const auto scale_idx = scaleIndexForData(i, block_size);
            ret[i] = toFloat<DTYPE>(m_scaleBytes.data(), m_dataBytes.data(), scale_idx, i);
        }

        return ret;
    }

    template <typename DTYPE>
    std::vector<uint8_t> DataGenerator<DTYPE>::packArray(BufferDesc                  src_desc,
                                                         const std::vector<uint8_t>& src)
    {
        if(!(src_desc.bit_size == 0 || src_desc.bit_size == 4 || src_desc.bit_size == 6
             || src_desc.bit_size == 8 || src_desc.bit_size == 16 || src_desc.bit_size == 32
             || src_desc.bit_size == 64))
            throw std::runtime_error("Error: Cannot generate packed array of this data type.");

        if(src_desc.array_size == 0)
            return std::vector<uint8_t>(0);

        if(src_desc.bit_size % 8 == 0)
            return src;

        const auto           packed_buffer_size = (src_desc.bit_size * src_desc.array_size + 7) / 8;
        std::vector<uint8_t> packed_buffer(packed_buffer_size, 0x00);

        switch(src_desc.bit_size)
        {
        case 4:
            for(index_t i = 0; i < src_desc.array_size; i++)
            {
                const auto dst = i / 2;
                if(i % 2 == 0)
                {
                    // save first half, write second half
                    packed_buffer[dst] = (packed_buffer[dst] & 0xf0) | (src[i] & 0x0f);
                }
                else
                {
                    // save second half, write first half
                    packed_buffer[dst] = (packed_buffer[dst] & 0x0f) | (src[i] << 4);
                }
            }
            break;
        case 6:
            for(index_t i = 0; i < src_desc.array_size; i++)
            {
                const auto dst      = (i * 6) / 8;
                const auto offset_i = i % 4;

                switch(offset_i)
                {
                case 0:
                    packed_buffer[dst] = (packed_buffer[dst] & 0xc0) | (src[i] & 0x3f);
                    break;
                case 1:
                    packed_buffer[dst] = (packed_buffer[dst] & 0x3f) | (src[i] << 6);
                    packed_buffer[dst + 1]
                        = (packed_buffer[dst + 1] & 0xf0) | ((src[i] & 0x3c) >> 2);
                    break;
                case 2:
                    packed_buffer[dst] = (packed_buffer[dst] & 0x0f) | (src[i] << 4);
                    packed_buffer[dst + 1]
                        = (packed_buffer[dst + 1] & 0xfc) | ((src[i] & 0x30) >> 4);
                    break;
                case 3:
                    packed_buffer[dst] = (packed_buffer[dst] & 0x03) | (src[i] << 2);
                    break;
                }
            }
            break;
        }

        return packed_buffer;
    }

    template <typename DTYPE>
    void DataGenerator<DTYPE>::setGenerator(int numThreads)
    {
        if(static_cast<int>(m_gen.size()) != numThreads)
            m_gen.resize(numThreads);

        for(auto i = 0; i < numThreads; i++)
            m_gen[i].seed(m_seed + i);
    }

    template <typename DTYPE>
    inline void DataGenerator<DTYPE>::generate_data_bounded(const std::vector<index_t>& size)
    {
        using namespace Constants;

        // checks
        if(m_options.min >= m_options.max)
            throw std::invalid_argument("Invalid bounds: min must be less than max.");

        const auto min = m_options.min;
        const auto max = m_options.max;

        const auto block_size = (isScaled<DTYPE>() ? m_options.blockScaling : 1);

        const bool no_neg = (min >= 0);
        const bool no_pos = (max <= 0);

        const auto dataBias         = static_cast<int32_t>(getDataBias<DTYPE>());
        const auto dataMantissaBits = getDataMantissaBits<DTYPE>();
        const auto dataExponentBits = getDataExponentBits<DTYPE>();
        const auto dataUnbiasedEMin = getDataUnBiasedEMin<DTYPE>();
        // setup scale distribution
        int32_t scaleBias   = getScaleBias<DTYPE>();
        int32_t min_scale   = getScaleUnBiasedEMin<DTYPE>();
        int32_t max_scale   = getScaleUnBiasedEMax<DTYPE>();
        int32_t max_pos_exp = max_scale + getDataUnBiasedEMax<DTYPE>();
        int32_t max_neg_exp = max_pos_exp;
        int32_t min_exp     = min_scale - dataBias;

        if(m_options.clampToF32)
        {
            min_scale   = std::max(F32MINEXP, min_scale);
            max_scale   = std::min(F32MAXEXP, max_scale);
            max_pos_exp = std::min(F32MAXEXP, max_pos_exp);
            max_neg_exp = std::min(F32MAXEXP, max_neg_exp);
            min_exp     = std::max(F32MINEXP, min_exp);
        }

        uint32_t biased_exp_of_max;
        uint32_t biased_exp_of_min;
        uint64_t man_of_min;
        uint64_t man_of_max;

        split_double(max, nullptr, &biased_exp_of_max, &man_of_max);
        split_double(min, nullptr, &biased_exp_of_min, &man_of_min);

        int32_t exp_of_max = static_cast<int32_t>(biased_exp_of_max) - F64BIAS;
        int32_t exp_of_min = static_cast<int32_t>(biased_exp_of_min) - F64BIAS;

        max_neg_exp = std::min(exp_of_min, max_neg_exp);
        max_pos_exp = std::min(exp_of_max, max_pos_exp);

        max_scale = std::min(
            max_scale,
            (min == 0 ? exp_of_max : (max == 0 ? exp_of_min : std::max(exp_of_max, exp_of_min))));

        if(no_neg && min != 0)
        {
            min_scale = std::max(exp_of_min, min_scale);
            min_exp   = std::max(exp_of_min, min_exp);
        }
        else if(no_pos && max != 0)
        {
            min_scale = std::max(exp_of_max, min_scale);
            min_exp   = std::max(exp_of_max, min_exp);
        }

        // maximum requested value cannot be represented as non-zero number in target type
        if(min_exp > std::max(max_pos_exp, max_neg_exp) && !hasFullRangeScale<DTYPE>())
        {
            // if zero within bounds -> return zeros
            if(min <= 0 && 0 <= max)
            {
                post_sprinkle(size, min_exp);
                return;
            }
            // else invalid bounds
            else
                throw std::invalid_argument("Invalid bounds: the max magnitude bound cannot be "
                                            "represented as a non-zero "
                                            "number and zero is not include in the bounds.");
        }

        // The requested range falls entirely below the type's minimum representable scale.
        // This can happen when the scale format has a narrow exponent range (e.g. E4M3, E5M3)
        // and the requested bounds are smaller than any value the type can represent.
        // Since zero is within bounds, generate zeros.
        if(max_scale < min_scale && !hasFullRangeScale<DTYPE>())
        {
            if(min <= 0 && 0 <= max)
            {
                post_sprinkle(size, min_exp);
                return;
            }
            else
                throw std::invalid_argument("Invalid bounds: the requested range is not "
                                            "representable by this type's scale format.");
        }

        if constexpr(hasFullRangeScale<DTYPE>())
        {
            using scaleInfo = scale_info_t<DTYPE>;

            std::vector<std::vector<uint8_t>> data_candidates(256);
            std::vector<uint8_t>              scale_candidates;
            for(const auto scale : enumerateFiniteNonzeroScaleBytes<scaleInfo>())
            {
                auto candidates = enumerateDataBytesForScale<DTYPE>(scale, min, max, true);
                if(!candidates.empty())
                {
                    data_candidates[scale] = std::move(candidates);
                    scale_candidates.push_back(scale);
                }
            }

            if(scale_candidates.empty())
            {
                if(min <= 0 && 0 <= max)
                {
                    post_sprinkle(size, min_exp);
                    return;
                }
                throw std::invalid_argument("Invalid bounds: no finite non-zero scaled value can "
                                            "represent the requested range.");
            }

            const auto numBlocks = numScaleBlocks(block_size);
#pragma omp parallel for num_threads(m_num_threads)
            for(index_t scale_i = 0; scale_i < numBlocks; scale_i++)
            {
                const auto tid = omp_get_thread_num();
                std::uniform_int_distribution<size_t> scale_dist(0, scale_candidates.size() - 1);
                const uint8_t                         stored_scale
                    = scale_candidates[scale_dist(m_gen[tid])];
                std::memcpy(&m_scaleBytes[scale_i * m_scaleDesc.byte_size],
                            &stored_scale,
                            m_scaleDesc.byte_size);

                const auto& candidates = data_candidates[stored_scale];
                std::uniform_int_distribution<size_t> data_dist(0, candidates.size() - 1);
                for(index_t block_i = 0; block_i < scaleBlockElementCount(scale_i, block_size); block_i++)
                {
                    const auto data_i = dataIndex(scale_i, block_i, block_size);
                    const auto result = candidates[data_dist(m_gen[tid])];
                    std::memcpy(&m_dataBytes[data_i * m_dataDesc.byte_size],
                                &result,
                                m_dataDesc.byte_size);
                }
            }
            post_sprinkle(size, min_exp);
            return;
        }

        std::uniform_int_distribution<> scale_dist(min_scale, max_scale);

        // other setup
        uint64_t dtype_max_norm;
        uint32_t dtype_max_norm_exp;
        uint64_t dtype_max_norm_man;

        setDataMax<DTYPE>(reinterpret_cast<uint8_t*>(&dtype_max_norm), 0, false, true);
        split_dynamic(dtype_max_norm,
                      dataExponentBits,
                      dataMantissaBits,
                      nullptr,
                      &dtype_max_norm_exp,
                      &dtype_max_norm_man);

        int32_t dtype_max_norm_biased_exp = static_cast<int32_t>(dtype_max_norm_exp) - dataBias;

        const auto numBlocks = numScaleBlocks(block_size);

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t scale_i = 0; scale_i < numBlocks; scale_i++)
        {
            const auto tid            = omp_get_thread_num();
            int32_t    ub_block_scale = 0;

            if constexpr(isScaled<DTYPE>())
            {
                ub_block_scale = scale_dist(m_gen[tid]);
                int32_t stored_scale
                    = (ub_block_scale + scaleBias) << getScaleMantissaBits<DTYPE>();
                std::memcpy(&m_scaleBytes[scale_i], &stored_scale, m_scaleDesc.byte_size);
            }

            for(index_t block_i = 0; block_i < scaleBlockElementCount(scale_i, block_size); block_i++)
            {
                //
                // compute index
                //
                const auto data_i = dataIndex(scale_i, block_i, block_size);

                // generate sign
                bool    sign;
                int32_t test_exp = ub_block_scale - dataBias;
                if(no_neg || test_exp > max_neg_exp)
                    sign = false;
                else if(no_pos || test_exp > max_pos_exp)
                    sign = true;
                else
                {
                    std::bernoulli_distribution sign_dist(0.5);
                    sign = sign_dist(m_gen[tid]);
                }

                // generate exponent
                int32_t exp_dist_max = std::min((sign ? max_neg_exp : max_pos_exp) - ub_block_scale,
                                                dtype_max_norm_biased_exp);
                int32_t exp_dist_min = std::max(min_exp - ub_block_scale, -dataBias);

                std::uniform_int_distribution<> exp_dist(exp_dist_min, exp_dist_max);
                int32_t                         ub_exp = exp_dist(m_gen[tid]);
                int32_t                         exp    = ub_exp + dataBias;

                // generate mantissa
                uint64_t mantissa = 0;

                uint64_t mantissa_dist_min = 0;
                uint64_t mantissa_dist_max = (ONE << dataMantissaBits) - 1;

                if(ub_exp + ub_block_scale == min_exp)
                {
                    if(no_neg && min != 0)
                    {
                        mantissa_dist_min = man_of_min >> (F64MANTISSABITS - dataMantissaBits);
                    }
                    else if(no_pos && max != 0)
                    {
                        mantissa_dist_min = man_of_max >> (F64MANTISSABITS - dataMantissaBits);
                    }
                }

                // if subnorm and subnorm exceeds min exponent
                if(exp == 0
                   && min_exp > dataUnbiasedEMin + ub_block_scale
                                    - static_cast<int32_t>(dataMantissaBits))
                {
                    uint64_t temp     = ONE << (static_cast<int32_t>(dataMantissaBits) + min_exp
                                            - dataUnbiasedEMin - ub_block_scale);
                    mantissa_dist_min = std::max(mantissa_dist_min, temp);
                }

                // if subnormal exp and zero not included
                if(exp == 0 && (min > 0 || max < 0))
                {
                    mantissa_dist_min = std::max(mantissa_dist_min, ONE);
                }

                if(ub_exp + ub_block_scale == (sign ? max_neg_exp : max_pos_exp))
                {
                    mantissa_dist_max
                        = (sign ? man_of_min : man_of_max) >> (F64MANTISSABITS - dataMantissaBits);
                }

                if(ub_exp == dtype_max_norm_biased_exp)
                {
                    mantissa_dist_max = std::min(mantissa_dist_max, dtype_max_norm_man);
                }

                std::uniform_int_distribution<> man_dist(mantissa_dist_min, mantissa_dist_max);
                mantissa = man_dist(m_gen[tid]);

                // assemble
                uint64_t result = static_cast<uint64_t>(sign)
                                  << (dataExponentBits + dataMantissaBits);
                result |= static_cast<uint64_t>(exp) << dataMantissaBits;
                result |= mantissa;

                std::memcpy(
                    &m_dataBytes[data_i * m_dataDesc.byte_size], &result, m_dataDesc.byte_size);
            }
        }
        post_sprinkle(size, min_exp);
    }

    template <typename DTYPE>
    void DataGenerator<DTYPE>::generate_data_bounded_alternating_sign(
        const std::vector<index_t>& size)
    {
        using namespace Constants;

        const auto dataBias         = static_cast<int32_t>(getDataBias<DTYPE>());
        const auto dataMantissaBits = getDataMantissaBits<DTYPE>();
        const auto max              = std::abs(m_options.max);

        const auto block_size = (isScaled<DTYPE>() ? m_options.blockScaling : 1);

        dimension_iterator ditr(size);

        // setup scale distribution
        int32_t max_scale = getScaleUnBiasedEMax<DTYPE>();
        int32_t max_exp   = getDataUnBiasedEMax<DTYPE>() + max_scale;

        if(m_options.clampToF32)
        {
            // min_scale = std::max(F32MINEXP, min_scale);
            max_scale = std::min(F32MAXEXP, max_scale);
            max_exp   = std::min(F32MAXEXP, max_exp);
            // min_exp   = std::max(F32MINEXP, min_exp);
        }

        uint32_t biased_exp_of_max;
        uint64_t man_of_max;
        split_double(max, nullptr, &biased_exp_of_max, &man_of_max);

        int32_t exp_of_max = biased_exp_of_max - F64BIAS;

        max_exp   = std::min(exp_of_max, max_exp);
        max_scale = std::min(exp_of_max, max_scale);

        // The requested |max| falls below the type's minimum representable scale: return zeros.
        if(max_scale < getScaleUnBiasedEMin<DTYPE>() && !hasFullRangeScale<DTYPE>())
        {
            post_sprinkle(size, isScaled<DTYPE>() ? -F64BIAS : -F32BIAS);
            return;
        }

        if constexpr(hasFullRangeScale<DTYPE>())
        {
            using scaleInfo = scale_info_t<DTYPE>;

            std::vector<std::vector<uint8_t>> pos_data_candidates(256);
            std::vector<std::vector<uint8_t>> neg_data_candidates(256);
            std::vector<uint8_t>              scale_candidates;
            for(const auto scale : enumerateFiniteNonzeroScaleBytes<scaleInfo>())
            {
                auto pos_candidates
                    = enumerateDataBytesForScale<DTYPE>(scale, -max, max, true, true, false);
                auto neg_candidates
                    = enumerateDataBytesForScale<DTYPE>(scale, -max, max, true, true, true);
                if(!pos_candidates.empty() && !neg_candidates.empty())
                {
                    pos_data_candidates[scale] = std::move(pos_candidates);
                    neg_data_candidates[scale] = std::move(neg_candidates);
                    scale_candidates.push_back(scale);
                }
            }

            if(scale_candidates.empty())
            {
                post_sprinkle(size, isScaled<DTYPE>() ? -F64BIAS : -F32BIAS);
                return;
            }

            const auto numBlocks = numScaleBlocks(block_size);
#pragma omp parallel for num_threads(m_num_threads)
            for(index_t scale_i = 0; scale_i < numBlocks; scale_i++)
            {
                const auto tid = omp_get_thread_num();
                std::uniform_int_distribution<size_t> scale_dist(0, scale_candidates.size() - 1);
                const uint8_t                         stored_scale
                    = scale_candidates[scale_dist(m_gen[tid])];
                std::memcpy(&m_scaleBytes[scale_i * m_scaleDesc.byte_size],
                            &stored_scale,
                            m_scaleDesc.byte_size);

                for(index_t block_i = 0; block_i < scaleBlockElementCount(scale_i, block_size); block_i++)
                {
                    const auto data_i     = dataIndex(scale_i, block_i, block_size);
                    const bool negative   = static_cast<bool>(data_i % 2);
                    const auto& candidates = negative ? neg_data_candidates[stored_scale]
                                                      : pos_data_candidates[stored_scale];
                    std::uniform_int_distribution<size_t> data_dist(0, candidates.size() - 1);
                    const auto result = candidates[data_dist(m_gen[tid])];
                    std::memcpy(&m_dataBytes[data_i * m_dataDesc.byte_size],
                                &result,
                                m_dataDesc.byte_size);
                }
            }
            post_sprinkle(size, isScaled<DTYPE>() ? -F64BIAS : -F32BIAS);
            return;
        }

        std::uniform_int_distribution<> scale_dist(getScaleUnBiasedEMin<DTYPE>(), max_scale);

        // other setup
        uint64_t dtype_max_norm;
        uint32_t dtype_max_norm_exp;
        uint64_t dtype_max_norm_man;

        setDataMax<DTYPE>(reinterpret_cast<uint8_t*>(&dtype_max_norm), 0, false, true);
        split_dynamic(dtype_max_norm,
                      getDataExponentBits<DTYPE>(),
                      dataMantissaBits,
                      nullptr,
                      &dtype_max_norm_exp,
                      &dtype_max_norm_man);

        int32_t dtype_max_norm_biased_exp = static_cast<int32_t>(dtype_max_norm_exp) - dataBias;

        const auto numBlocks = numScaleBlocks(block_size);

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t scale_i = 0; scale_i < numBlocks; scale_i++)
        {
            int32_t    ub_block_scale = 0;
            int32_t    block_scale    = 0;
            const auto tid            = omp_get_thread_num();

            //
            // generate random block
            //
            if constexpr(isScaled<DTYPE>())
            {
                ub_block_scale      = scale_dist(m_gen[tid]);
                block_scale         = ub_block_scale + getScaleBias<DTYPE>();
                int32_t stored_scale = block_scale << getScaleMantissaBits<DTYPE>();
                std::memcpy(&m_scaleBytes[scale_i], &stored_scale, m_scaleDesc.byte_size);
            }

            for(index_t block_i = 0; block_i < scaleBlockElementCount(scale_i, block_size); block_i++)
            {
                //
                // compute index
                //
                auto data_i = dataIndex(scale_i, block_i, block_size);

                // generate sign
                bool sign = static_cast<bool>(data_i % 2);

                // generate exponent
                int32_t exp_dist_max
                    = std::min(max_exp - ub_block_scale, dtype_max_norm_biased_exp);
                int32_t exp_dist_min = -dataBias;

                // set value to 0
                if(exp_dist_max < exp_dist_min)
                {
                    continue;
                }

                std::uniform_int_distribution<> exp_dist(exp_dist_min, exp_dist_max);
                int32_t                         ub_exp = exp_dist(m_gen[tid]);
                int32_t                         exp    = ub_exp + dataBias;

                // generate mantissa
                uint64_t mantissa = 0;

                uint64_t mantissa_dist_min = 0;
                uint64_t mantissa_dist_max = (ONE << dataMantissaBits) - 1;

                if(ub_exp + ub_block_scale == max_exp)
                {
                    mantissa_dist_max = man_of_max >> (F64MANTISSABITS - dataMantissaBits);
                }

                if(ub_exp == dtype_max_norm_biased_exp)
                {
                    mantissa_dist_max = std::min(mantissa_dist_max, dtype_max_norm_man);
                }

                std::uniform_int_distribution<> man_dist(mantissa_dist_min, mantissa_dist_max);
                mantissa = man_dist(m_gen[tid]);

                // assemble
                uint64_t result = static_cast<uint64_t>(sign)
                                  << (getDataExponentBits<DTYPE>() + dataMantissaBits);
                result |= static_cast<uint64_t>(exp) << dataMantissaBits;
                result |= mantissa;

                std::memcpy(
                    &m_dataBytes[data_i * m_dataDesc.byte_size], &result, m_dataDesc.byte_size);
            }
        }
        post_sprinkle(size, isScaled<DTYPE>() ? -F64BIAS : -F32BIAS);
    }

    template <typename DTYPE>
    void DataGenerator<DTYPE>::generate_data_unbounded(const std::vector<index_t>& size)
    {
        using namespace Constants;

        const auto block_size = (isScaled<DTYPE>() ? m_options.blockScaling : 1);

        dimension_iterator ditr(size);

        const auto dataBias          = static_cast<int32_t>(getDataBias<DTYPE>());
        const auto dataMantissaBits  = getDataMantissaBits<DTYPE>();
        const auto dataExponentBits  = getDataExponentBits<DTYPE>();
        const auto dataUnbiasedEMin  = getDataUnBiasedEMin<DTYPE>();
        auto       scaleBias         = getScaleBias<DTYPE>();
        const auto scaleBiasedEMax   = getScaleBiasedEMax<DTYPE>();
        const auto scaleBiasedEMin   = getScaleBiasedEMin<DTYPE>();
        const auto scaleUnbiasedEMax = getScaleUnBiasedEMax<DTYPE>();
        const auto scaleUnbiasedEMin = getScaleUnBiasedEMin<DTYPE>();

        const int32_t  subnorm_min_exp = dataUnbiasedEMin - dataMantissaBits;
        const uint64_t max             = (ONE << m_dataDesc.bit_size) - 1;
        const auto     numBlocks       = numScaleBlocks(block_size);

        if constexpr(hasFullRangeScale<DTYPE>())
        {
            using scaleInfo = scale_info_t<DTYPE>;

            const auto scale_candidates = enumerateFiniteNonzeroScaleBytes<scaleInfo>();
#pragma omp parallel for num_threads(m_num_threads)
            for(index_t scale_i = 0; scale_i < numBlocks; scale_i++)
            {
                const auto tid = omp_get_thread_num();
                std::uniform_int_distribution<size_t> scale_dist(0, scale_candidates.size() - 1);
                const uint8_t                         stored_scale
                    = scale_candidates[scale_dist(m_gen[tid])];
                std::memcpy(&m_scaleBytes[scale_i * m_scaleDesc.byte_size],
                            &stored_scale,
                            m_scaleDesc.byte_size);

                std::uniform_int_distribution<uint64_t> data_dist(0, max);
                for(index_t block_i = 0; block_i < scaleBlockElementCount(scale_i, block_size); block_i++)
                {
                    const auto data_i = dataIndex(scale_i, block_i, block_size);

                    uint64_t d;
                    do
                    {
                        d = data_dist(m_gen[tid]);
                    } while((!m_options.includeNaN
                             && isNaN<DTYPE>(&stored_scale,
                                             reinterpret_cast<uint8_t*>(&d),
                                             0,
                                             0))
                            || (!m_options.includeInf
                                && isInf<DTYPE>(&stored_scale,
                                                reinterpret_cast<uint8_t*>(&d),
                                                0,
                                                0)));

                    std::memcpy(&m_dataBytes[data_i * m_dataDesc.byte_size],
                                &d,
                                m_dataDesc.byte_size);
                }
            }

            post_sprinkle(size, isScaled<DTYPE>() ? -F64BIAS : -F32BIAS);
            return;
        }

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t scale_i = 0; scale_i < numBlocks; scale_i++)
        {
            const auto tid = omp_get_thread_num();

            std::uniform_int_distribution<uint64_t> data_dist(0, max);

            int32_t max_exp = std::numeric_limits<int32_t>::min();
            int32_t min_exp = std::numeric_limits<int32_t>::max();
            for(index_t block_i = 0; block_i < scaleBlockElementCount(scale_i, block_size); block_i++)
            {
                //
                // compute index
                //
                index_t data_i = dataIndex(scale_i, block_i, block_size);

                //
                // generate random block
                //
                uint64_t d;
                do
                {
                    d = data_dist(m_gen[tid]);
                } while((!m_options.includeNaN
                         && isNaN<DTYPE>(reinterpret_cast<uint8_t*>(&scaleBias),
                                         reinterpret_cast<uint8_t*>(&d),
                                         0,
                                         0))
                        || (!m_options.includeInf
                            && isInf<DTYPE>(reinterpret_cast<uint8_t*>(&scaleBias),
                                            reinterpret_cast<uint8_t*>(&d),
                                            0,
                                            0)));

                const int32_t exp
                    = getExponentValue(d, dataMantissaBits, dataExponentBits) - dataBias;

                max_exp = std::max(max_exp, exp);

                if(exp != -dataBias)
                {
                    min_exp = std::min(min_exp, exp);
                }
                else
                {
                    min_exp = std::min(min_exp, subnorm_min_exp);
                }

                std::memcpy(&m_dataBytes[data_i * m_dataDesc.byte_size], &d, m_dataDesc.byte_size);
                //
                // Generate scale
                //
                if(isScaled<DTYPE>() && block_i == scaleBlockElementCount(scale_i, block_size) - 1)
                {
                    int32_t scaleMax = scaleBiasedEMax;
                    int32_t scaleMin = scaleBiasedEMin;

                    if(m_options.clampToF32)
                    {
                        scaleMax = std::min(F32MAXEXP - max_exp, scaleUnbiasedEMax) + scaleBias;
                        scaleMin = std::max(F32MINEXP - min_exp, scaleUnbiasedEMin) + scaleBias;
                    }

                    std::uniform_int_distribution<> scale_dist(scaleMin, scaleMax);

                    const auto biased_exp = scale_dist(m_gen[tid]);
                    const int32_t stored  = biased_exp << getScaleMantissaBits<DTYPE>();
                    std::memcpy(&m_scaleBytes[scale_i], &stored, m_scaleDesc.byte_size);

                    // reset per block values
                    max_exp = std::numeric_limits<int32_t>::min();
                    min_exp = std::numeric_limits<int32_t>::max();
                }
            }
        }

        post_sprinkle(size, isScaled<DTYPE>() ? -F64BIAS : -F32BIAS);
    }

    template <typename DTYPE>
    void DataGenerator<DTYPE>::generate_data_identity(const std::vector<index_t>& size,
                                                      const std::vector<index_t>& stride)
    {
        if(size.size() != 2)
            throw std::invalid_argument(
                "Invalid dimensions: Identity data pattern is valid only for two dimensions.");

        const auto rank = std::min(size[0], size[1]);

        std::vector<uint8_t> d_one(m_dataDesc.byte_size, 0x00);
        std::vector<uint8_t> s_one(m_scaleDesc.byte_size, 0x00);

        setOne<DTYPE>(s_one.data(), d_one.data(), 0, 0, m_options.forceDenorm);

        // Set ALL scales to neutral (1.0) first - this is critical for MX types
        // Without this, off-diagonal elements have scale=0 which corrupts data interpretation
#pragma omp parallel for num_threads(m_num_threads)
        for(index_t i = 0; i < m_scaleDesc.array_size; i++)
        {
            std::memcpy(&m_scaleBytes[i * m_scaleDesc.byte_size], &s_one[0], m_scaleDesc.byte_size);
        }

        // Set diagonal elements to 1
#pragma omp parallel for num_threads(m_num_threads)
        for(index_t i = 0; i < rank; i++)
        {
            const auto diag_index = i * stride[0] + i * stride[1];
            const auto data_index = diag_index * m_dataDesc.byte_size;

            std::memcpy(&m_dataBytes[data_index], &d_one[0], m_dataDesc.byte_size);
        }
    }

    template <typename DTYPE>
    inline void DataGenerator<DTYPE>::generate_data_ones()
    {
        std::vector<uint8_t> d_one(m_dataDesc.byte_size, 0x00);
        std::vector<uint8_t> s_one(m_scaleDesc.byte_size, 0x00);

        setOne<DTYPE>(s_one.data(), d_one.data(), 0, 0, m_options.forceDenorm);

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t i = 0; i < m_dataDesc.array_size; i++)
        {
            std::memcpy(&m_dataBytes[i * m_dataDesc.byte_size], &d_one[0], m_dataDesc.byte_size);
        }

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t i = 0; i < m_scaleDesc.array_size; i++)
        {
            std::memcpy(&m_scaleBytes[i * m_scaleDesc.byte_size], &s_one[0], m_scaleDesc.byte_size);
        }
    }

    // Broadcasts the low `byte_size` bytes of `bits` to every data element and
    // a neutral 1.0 scale to every block. setOne supplies the per-DTYPE scale=1.0
    // encoding (E8M0_127, E5M3 0x78, E4M3 0x38).
    template <typename DTYPE>
    inline void DataGenerator<DTYPE>::generate_data_constant_bits(uint64_t bits)
    {
        if(m_dataDesc.byte_size > sizeof(bits))
            throw std::runtime_error(
                "DataGenerator::generate_data_constant_bits: data byte_size "
                "exceeds 8; widen the bits carrier before adding such a type.");

        std::vector<uint8_t> s_one(m_scaleDesc.byte_size, 0x00);
        std::vector<uint8_t> d_dummy(m_dataDesc.byte_size, 0x00);
        setOne<DTYPE>(s_one.data(), d_dummy.data(), 0, 0, /*subNormal=*/false);

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t i = 0; i < m_dataDesc.array_size; i++)
        {
            std::memcpy(
                &m_dataBytes[i * m_dataDesc.byte_size], &bits, m_dataDesc.byte_size);
        }

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t i = 0; i < m_scaleDesc.array_size; i++)
        {
            std::memcpy(&m_scaleBytes[i * m_scaleDesc.byte_size], &s_one[0], m_scaleDesc.byte_size);
        }
    }

    template <typename DTYPE>
    inline void DataGenerator<DTYPE>::generate_data_twos()
    {
        generate_data_constant_bits(satConvertToType<DTYPE>(2.0f));
    }

    template <typename DTYPE>
    inline void DataGenerator<DTYPE>::generate_data_neg_ones()
    {
        generate_data_constant_bits(satConvertToType<DTYPE>(-1.0f));
    }

    // Reads the low `byte_size` bytes of `src` into a uint64_t (little-endian).
    // The memcpy-into-low-bytes idiom only matches the byte order in `src`
    // when the host is little-endian; ROCm targets all are, but make the
    // assumption explicit so a future big-endian port doesn't quietly
    // miscompile.
    inline uint64_t read_data_bits_le(uint8_t const* src, index_t byte_size)
    {
#if __cpp_lib_endian >= 201907L
        static_assert(std::endian::native == std::endian::little,
                      "read_data_bits_le: implementation assumes a "
                      "little-endian host (matches all current ROCm targets).");
#endif
        uint64_t bits = 0;
        std::memcpy(&bits, src, byte_size);
        return bits;
    }

    template <typename DTYPE>
    inline void DataGenerator<DTYPE>::generate_data_max_vals()
    {
        std::vector<uint8_t> d_max(m_dataDesc.byte_size, 0x00);
        setDataMax<DTYPE>(d_max.data(), 0, /*subNormal=*/false, /*positive=*/true);
        generate_data_constant_bits(read_data_bits_le(d_max.data(), m_dataDesc.byte_size));
    }

    template <typename DTYPE>
    inline void DataGenerator<DTYPE>::generate_data_denorm_maxs()
    {
        std::vector<uint8_t> d_max(m_dataDesc.byte_size, 0x00);
        setDataMax<DTYPE>(d_max.data(), 0, /*subNormal=*/true, /*positive=*/true);
        generate_data_constant_bits(read_data_bits_le(d_max.data(), m_dataDesc.byte_size));
    }

    template <typename DTYPE>
    inline void DataGenerator<DTYPE>::generate_data_denorm_mins()
    {
        // Smallest non-zero subnormal (mantissa LSB) is 0x1 across every
        // supported DTYPE.
        generate_data_constant_bits(uint64_t{0x1});
    }

    template <typename DTYPE>
    inline void DataGenerator<DTYPE>::generate_data_nans()
    {
        std::vector<uint8_t> s_nan(m_scaleDesc.byte_size, 0x00);
        std::vector<uint8_t> d_nan(m_dataDesc.byte_size, 0x00);
        setOne<DTYPE>(s_nan.data(), d_nan.data(), 0, 0, /*subNormal=*/false);
        setNaN<DTYPE>(s_nan.data(), d_nan.data(), 0, 0);

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t i = 0; i < m_dataDesc.array_size; i++)
        {
            std::memcpy(&m_dataBytes[i * m_dataDesc.byte_size], &d_nan[0], m_dataDesc.byte_size);
        }

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t i = 0; i < m_scaleDesc.array_size; i++)
        {
            std::memcpy(&m_scaleBytes[i * m_scaleDesc.byte_size], &s_nan[0], m_scaleDesc.byte_size);
        }
    }

    template <typename DTYPE>
    inline void DataGenerator<DTYPE>::generate_data_infs()
    {
        // Throw rather than silently produce ones via setInf's documented
        // no-op for types that lack an Inf encoding. (bf16/fp16/f32 and
        // F8 E5M2 do have one; F8 E4M3 and the MX FP4 / FP6 variants
        // don't.)
        if constexpr(!DTYPE::dataInfo.hasInf)
        {
            throw std::runtime_error(
                "DataGenerator: Inf init mode is not supported because this "
                "data type has no Inf representation.");
        }
        else
        {
            std::vector<uint8_t> s_inf(m_scaleDesc.byte_size, 0x00);
            std::vector<uint8_t> d_inf(m_dataDesc.byte_size, 0x00);
            setOne<DTYPE>(s_inf.data(), d_inf.data(), 0, 0, /*subNormal=*/false);
            setInf<DTYPE>(s_inf.data(), d_inf.data(), 0, 0);

#pragma omp parallel for num_threads(m_num_threads)
            for(index_t i = 0; i < m_dataDesc.array_size; i++)
            {
                std::memcpy(
                    &m_dataBytes[i * m_dataDesc.byte_size], &d_inf[0], m_dataDesc.byte_size);
            }

#pragma omp parallel for num_threads(m_num_threads)
            for(index_t i = 0; i < m_scaleDesc.array_size; i++)
            {
                std::memcpy(
                    &m_scaleBytes[i * m_scaleDesc.byte_size], &s_inf[0], m_scaleDesc.byte_size);
            }
        }
    }

    template <typename DTYPE>
    inline void DataGenerator<DTYPE>::generate_data_rand_int(int lo, int hi)
    {
        if(lo > hi)
            throw std::invalid_argument(
                "DataGenerator::generate_data_rand_int: lo must be <= hi");

        std::vector<uint8_t> s_one(m_scaleDesc.byte_size, 0x00);
        std::vector<uint8_t> d_dummy(m_dataDesc.byte_size, 0x00);
        setOne<DTYPE>(s_one.data(), d_dummy.data(), 0, 0, /*subNormal=*/false);

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t i = 0; i < m_scaleDesc.array_size; i++)
        {
            std::memcpy(&m_scaleBytes[i * m_scaleDesc.byte_size], &s_one[0], m_scaleDesc.byte_size);
        }

        // satConvertToType saturates out-of-range values rather than wrapping.
        // `uniform_int_distribution<int>` is stateless across calls so it's
        // shared between threads (operator() takes the per-thread engine by
        // ref). Hoisting matches generate_data_rand etc.
        std::uniform_int_distribution<int> dist(lo, hi);
#pragma omp parallel for num_threads(m_num_threads)
        for(index_t i = 0; i < m_dataDesc.array_size; i++)
        {
            int const      tid  = omp_get_thread_num();
            int const      v    = dist(m_gen[tid]);
            uint64_t const bits = satConvertToType<DTYPE>(static_cast<float>(v));
            std::memcpy(&m_dataBytes[i * m_dataDesc.byte_size], &bits, m_dataDesc.byte_size);
        }
    }

    template <typename DTYPE>
    inline void DataGenerator<DTYPE>::generate_data_maf1_0(Maf1_0 const&               mode,
                                                           const std::vector<index_t>& size,
                                                           const std::vector<index_t>& stride)
    {
        if constexpr(!isScaled<DTYPE>())
        {
            throw std::invalid_argument(
                "DataGenerator::generate_data_maf1_0: Maf1_0 needs a block-scaled data type");
        }
        else
        {
            // size and stride are stride-sorted; m_perm maps them back to the caller's order.
            const auto n_size = size.size();
            if(!(mode.scale > 0.0) || !std::isfinite(mode.scale))
                throw std::invalid_argument(
                    "DataGenerator::generate_data_maf1_0: scale must be positive and finite");
            if(!mode.indexStrides.empty() && mode.indexStrides.size() != n_size)
                throw std::invalid_argument("DataGenerator::generate_data_maf1_0: indexStrides "
                                            "must be empty or have one entry per dimension");
            // The scale blocks tile memory in runs of the contiguous dimension, so a buffer that
            // is not a whole number of runs (e.g. sizes {6, 5}, strides {1, 7}) would leave its
            // tail unwritten.
            if(m_contiguousDim > 0 && m_dataDesc.array_size % m_contiguousDim != 0)
                throw std::invalid_argument(
                    "DataGenerator::generate_data_maf1_0: the buffer size must be a multiple of "
                    "the contiguous dimension");
            // The offset decoder below peels coordinates off largest stride first, which only
            // inverts nested layouts: each stride at least the span of the smaller dimensions
            // (true for dense and padded-leading-dimension tensors). Sizes {2, 2, 2}, strides
            // {1, 5, 9} are not (9 < 5 * 2): offset 14 = 5 + 9 would be mistaken for padding.
            for(index_t d = 0, span = 1; d < n_size; d++)
            {
                if(size[d] == 1)
                    continue;
                if(stride[d] < span)
                    throw std::invalid_argument(
                        "DataGenerator::generate_data_maf1_0: each stride must be at least the "
                        "span of the smaller-stride dimensions");
                span = stride[d] * size[d];
            }

            // Index stride of each sorted dimension; the dense default runs over the
            // caller's dimension order.
            std::vector<index_t> denseStrides(n_size);
            for(index_t d = 0, acc = 1; d < n_size; d++)
            {
                denseStrides[d] = acc;
                acc *= size[std::find(m_perm.begin(), m_perm.end(), d) - m_perm.begin()];
            }
            std::vector<index_t> sortedIndexStrides(n_size);
            for(index_t i = 0; i < n_size; i++)
                sortedIndexStrides[i] = mode.indexStrides.empty() ? denseStrides[m_perm[i]]
                                                                  : mode.indexStrides[m_perm[i]];

            const uint8_t scale      = nearestScaleByteRne(sortedFiniteScales<DTYPE>(), mode.scale);
            const auto    block_size = m_options.blockScaling;
            const auto    numBlocks  = numScaleBlocks(block_size);

            // Element codes under a scale of one.
            std::vector<uint8_t> s_one(m_scaleDesc.byte_size, 0x00);
            std::vector<uint8_t> d_dummy(m_dataDesc.byte_size, 0x00);
            setOne<DTYPE>(s_one.data(), d_dummy.data(), 0, 0, /*subNormal=*/false);
            const uint8_t signBit = static_cast<uint8_t>(
                1u << (DTYPE::dataInfo.exponentBits + DTYPE::dataInfo.mantissaBits));
            const auto    magnitudes = sortedNonNegativeCodes<DTYPE>(s_one[0], signBit);
            const uint8_t zero       = maf2_0ElementCode(0.0, magnitudes, signBit);

#pragma omp parallel for num_threads(m_num_threads)
            for(index_t scale_i = 0; scale_i < numBlocks; scale_i++)
            {
                std::memcpy(
                    &m_scaleBytes[scale_i * m_scaleDesc.byte_size], &scale, m_scaleDesc.byte_size);

                for(index_t block_i = 0; block_i < scaleBlockElementCount(scale_i, block_size);
                    block_i++)
                {
                    const auto data_i = dataIndex(scale_i, block_i, block_size);

                    // Memory offset -> coordinates, largest stride first; an offset that is
                    // not an element is padding. Size-1 dimensions are skipped so that one
                    // sharing a stride cannot claim the offset.
                    uint64_t idx     = mode.indexOffset;
                    index_t  rest    = data_i;
                    bool     padding = false;
                    for(index_t d = n_size; d-- > 0;)
                    {
                        if(size[d] == 1)
                            continue;
                        const index_t coord = rest / stride[d];
                        rest -= coord * stride[d];
                        if(coord >= size[d])
                        {
                            padding = true;
                            break;
                        }
                        idx += coord * sortedIndexStrides[d];
                    }
                    padding = padding || rest != 0;

                    const double  x = static_cast<double>(idx);
                    const uint8_t code
                        = padding ? zero
                                  : maf2_0ElementCode(mode.useCos ? std::cos(x) : std::sin(x),
                                                      magnitudes,
                                                      signBit);
                    std::memcpy(
                        &m_dataBytes[data_i * m_dataDesc.byte_size], &code, m_dataDesc.byte_size);
                }
            }
        }
    }

    template <typename DTYPE>
    inline void DataGenerator<DTYPE>::generate_data_maf2_0(Maf2_0 const& mode)
    {
        if constexpr(!isScaled<DTYPE>())
        {
            throw std::invalid_argument(
                "DataGenerator::generate_data_maf2_0: Maf2_0 needs a block-scaled data type");
        }
        else
        {
            if(!mode.normalScale && !mode.unitScaleNormalData
               && (mode.n < 0 || mode.n > (1 << 20)))
                throw std::invalid_argument(
                    "DataGenerator::generate_data_maf2_0: n must be in [0, 2^20]");
            // Unit scale takes precedence over normal scales, so only validate what is drawn.
            if(mode.normalScale && !mode.unitScaleNormalData
               && !(mode.scaleStdDev > 0.0 && std::isfinite(mode.scaleStdDev)
                    && std::isfinite(mode.scaleMean)))
                throw std::invalid_argument("DataGenerator::generate_data_maf2_0: scaleStdDev must "
                                            "be positive and finite, scaleMean finite");
            // As in generate_data_maf1_0: the scale blocks tile memory in runs of the contiguous
            // dimension.
            if(m_contiguousDim > 0 && m_dataDesc.array_size % m_contiguousDim != 0)
                throw std::invalid_argument(
                    "DataGenerator::generate_data_maf2_0: the buffer size must be a multiple of "
                    "the contiguous dimension");

            // n is only validated, and only used, by the binomial scales.
            const bool binomial = !mode.normalScale && !mode.unitScaleNormalData;
            const int  trials   = binomial ? 2 * mode.n + 1 : 0;
            const auto scaleForK
                = binomial ? maf2_0ScaleBytes<DTYPE>(mode.n, mode.center) : std::vector<uint8_t>{};
            const auto scales     = sortedFiniteScales<DTYPE>();
            const auto block_size = m_options.blockScaling;
            const auto numBlocks  = numScaleBlocks(block_size);

            // Finite data encodings: decode every code under a scale of one.
            std::vector<uint8_t> s_one(m_scaleDesc.byte_size, 0x00);
            std::vector<uint8_t> d_dummy(m_dataDesc.byte_size, 0x00);
            setOne<DTYPE>(s_one.data(), d_dummy.data(), 0, 0, /*subNormal=*/false);
            const auto codes
                = enumerateDataBytesForScale<DTYPE>(s_one[0],
                                                    -std::numeric_limits<double>::infinity(),
                                                    std::numeric_limits<double>::infinity(),
                                                    /*requireNonzero=*/false);

            // Unit-scale data: N(0, 1) elements rounded to the element format.
            const uint8_t signBit = static_cast<uint8_t>(
                1u << (DTYPE::dataInfo.exponentBits + DTYPE::dataInfo.mantissaBits));
            const auto magnitudes = sortedNonNegativeCodes<DTYPE>(s_one[0], signBit);

            // One normal distribution per thread: libstdc++ caches a spare draw in it.
            // scaleMean and scaleStdDev are only validated, and only drawn from, for normal scales.
            std::vector<std::normal_distribution<double>> normal_dist(
                m_num_threads,
                mode.normalScale && !mode.unitScaleNormalData
                    ? std::normal_distribution<double>(mode.scaleMean, mode.scaleStdDev)
                    : std::normal_distribution<double>(0.0, 1.0));

            // Per block: the scale draw, then the block's elements in order.
            std::uniform_int_distribution<size_t> code_dist(0, codes.size() - 1);
#pragma omp parallel for num_threads(m_num_threads)
            for(index_t scale_i = 0; scale_i < numBlocks; scale_i++)
            {
                const auto    tid   = omp_get_thread_num();
                const uint8_t scale = mode.unitScaleNormalData ? s_one[0]
                                      : mode.normalScale
                                          ? maf2_0NormalScaleByte<DTYPE>(
                                              normal_dist[tid](m_gen[tid]), scales)
                                          : scaleForK[binomialHalf(m_gen[tid], trials)];
                std::memcpy(
                    &m_scaleBytes[scale_i * m_scaleDesc.byte_size], &scale, m_scaleDesc.byte_size);

                for(index_t block_i = 0; block_i < scaleBlockElementCount(scale_i, block_size);
                    block_i++)
                {
                    const auto    data_i = dataIndex(scale_i, block_i, block_size);
                    const uint8_t code
                        = mode.unitScaleNormalData
                              ? maf2_0ElementCode(normal_dist[tid](m_gen[tid]), magnitudes, signBit)
                              : codes[code_dist(m_gen[tid])];
                    std::memcpy(
                        &m_dataBytes[data_i * m_dataDesc.byte_size], &code, m_dataDesc.byte_size);
                }
            }
        }
    }

    template <typename DTYPE>
    inline void DataGenerator<DTYPE>::generate_data_maf2_1(Maf2_1 const& mode)
    {
        if constexpr(!isScaled<DTYPE>())
        {
            throw std::invalid_argument(
                "DataGenerator::generate_data_maf2_1: Maf2_1 needs a block-scaled data type");
        }
        else
        {
            // uniform_real_distribution also needs a finite span dataMax - dataMin.
            if(!std::isfinite(mode.dataMin) || !std::isfinite(mode.dataMax)
               || !(mode.dataMin < mode.dataMax) || !std::isfinite(mode.dataMax - mode.dataMin))
                throw std::invalid_argument("DataGenerator::generate_data_maf2_1: dataMin and "
                                            "dataMax must be finite with dataMin < dataMax and a "
                                            "finite dataMax - dataMin");
            if(!std::isfinite(mode.scaleMax) || !(mode.scaleMin >= 0.0)
               || !(mode.scaleMin < mode.scaleMax))
                throw std::invalid_argument("DataGenerator::generate_data_maf2_1: scaleMin and "
                                            "scaleMax must be finite with 0 <= scaleMin < "
                                            "scaleMax");
            // generate() already ran maf2_1CheckLayout on the layout.

            constexpr bool powerOfTwoScale = scale_info_t<DTYPE>::mantissaBits == 0;
            const auto     scales          = sortedFiniteScales<DTYPE>();
            const auto     pow2Scales
                = powerOfTwoScale ? maf2_1PowerOfTwoScaleBytes(mode.scaleMin, mode.scaleMax, scales)
                                  : std::vector<uint8_t>{};
            const auto block_size = m_options.blockScaling;
            const auto numBlocks  = numScaleBlocks(block_size);

            // Element magnitudes under a scale of one, for rounding each draw.
            std::vector<uint8_t> s_one(m_scaleDesc.byte_size, 0x00);
            std::vector<uint8_t> d_dummy(m_dataDesc.byte_size, 0x00);
            setOne<DTYPE>(s_one.data(), d_dummy.data(), 0, 0, /*subNormal=*/false);
            const uint8_t signBit = static_cast<uint8_t>(
                1u << (DTYPE::dataInfo.exponentBits + DTYPE::dataInfo.mantissaBits));
            const auto magnitudes = sortedNonNegativeCodes<DTYPE>(s_one[0], signBit);

            // The distributions keep no state between draws, so each thread can use a copy.
            std::uniform_real_distribution<double> data_dist(mode.dataMin, mode.dataMax);
            std::uniform_real_distribution<double> scale_dist(mode.scaleMin, mode.scaleMax);
            std::uniform_int_distribution<size_t>  pow2_dist(
                0, pow2Scales.empty() ? 0 : pow2Scales.size() - 1);

            // Per block: the scale draw, then the block's elements in order.
#pragma omp parallel for num_threads(m_num_threads) firstprivate(data_dist, scale_dist, pow2_dist)
            for(index_t scale_i = 0; scale_i < numBlocks; scale_i++)
            {
                const auto    tid   = omp_get_thread_num();
                const uint8_t scale = powerOfTwoScale
                                          ? pow2Scales[pow2_dist(m_gen[tid])]
                                          : nearestScaleByteRne(scales, scale_dist(m_gen[tid]));
                std::memcpy(
                    &m_scaleBytes[scale_i * m_scaleDesc.byte_size], &scale, m_scaleDesc.byte_size);

                for(index_t block_i = 0; block_i < scaleBlockElementCount(scale_i, block_size);
                    block_i++)
                {
                    const auto    data_i = dataIndex(scale_i, block_i, block_size);
                    const uint8_t code
                        = maf2_0ElementCode(data_dist(m_gen[tid]), magnitudes, signBit);
                    std::memcpy(
                        &m_dataBytes[data_i * m_dataDesc.byte_size], &code, m_dataDesc.byte_size);
                }
            }
        }
    }

    template <typename DTYPE>
    void DataGenerator<DTYPE>::generate_data_sequential(const std::vector<index_t>& size,
                                                        const std::vector<index_t>& stride)
    {
        if(size.size() != 2)
            throw std::invalid_argument(
                "Invalid dimensions: Sequential data pattern is valid only for two dimensions.");

        const auto rows = size[0];
        const auto cols = size[1];

        // Set all scales to neutral (1.0)
        std::vector<uint8_t> s_one(m_scaleDesc.byte_size, 0x00);
        std::vector<uint8_t> d_one(m_dataDesc.byte_size, 0x00);
        setOne<DTYPE>(s_one.data(), d_one.data(), 0, 0, m_options.forceDenorm);

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t i = 0; i < m_scaleDesc.array_size; i++)
        {
            std::memcpy(&m_scaleBytes[i * m_scaleDesc.byte_size], &s_one[0], m_scaleDesc.byte_size);
        }

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t row = 0; row < rows; row++)
        {
            for(index_t col = 0; col < cols; col++)
            {
                const auto flat_index = row * stride[0] + col * stride[1];
                const auto data_index = flat_index * m_dataDesc.byte_size;

                // Value = (row * cols + col) mod 256 to keep values small
                float    value  = static_cast<float>((row * cols + col) % 256);
                uint64_t result = satConvertToType<DTYPE>(value);

                std::memcpy(&m_dataBytes[data_index], &result, m_dataDesc.byte_size);
            }
        }
    }

    template <typename DTYPE>
    void DataGenerator<DTYPE>::generate_data_row_index(const std::vector<index_t>& size,
                                                       const std::vector<index_t>& stride)
    {
        if(size.size() != 2)
            throw std::invalid_argument(
                "Invalid dimensions: RowIndex data pattern is valid only for two dimensions.");

        const auto rows = size[0];
        const auto cols = size[1];

        // Set all scales to neutral (1.0)
        std::vector<uint8_t> s_one(m_scaleDesc.byte_size, 0x00);
        std::vector<uint8_t> d_one(m_dataDesc.byte_size, 0x00);
        setOne<DTYPE>(s_one.data(), d_one.data(), 0, 0, m_options.forceDenorm);

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t i = 0; i < m_scaleDesc.array_size; i++)
        {
            std::memcpy(&m_scaleBytes[i * m_scaleDesc.byte_size], &s_one[0], m_scaleDesc.byte_size);
        }

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t row = 0; row < rows; row++)
        {
            // Value = row mod 256 to keep values small
            float    value  = static_cast<float>(row % 256);
            uint64_t result = satConvertToType<DTYPE>(value);

            for(index_t col = 0; col < cols; col++)
            {
                const auto flat_index = row * stride[0] + col * stride[1];
                const auto data_index = flat_index * m_dataDesc.byte_size;

                std::memcpy(&m_dataBytes[data_index], &result, m_dataDesc.byte_size);
            }
        }
    }

    template <typename DTYPE>
    void DataGenerator<DTYPE>::generate_data_col_index(const std::vector<index_t>& size,
                                                       const std::vector<index_t>& stride)
    {
        if(size.size() != 2)
            throw std::invalid_argument(
                "Invalid dimensions: ColIndex data pattern is valid only for two dimensions.");

        const auto rows = size[0];
        const auto cols = size[1];

        // Set all scales to neutral (1.0)
        std::vector<uint8_t> s_one(m_scaleDesc.byte_size, 0x00);
        std::vector<uint8_t> d_one(m_dataDesc.byte_size, 0x00);
        setOne<DTYPE>(s_one.data(), d_one.data(), 0, 0, m_options.forceDenorm);

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t i = 0; i < m_scaleDesc.array_size; i++)
        {
            std::memcpy(&m_scaleBytes[i * m_scaleDesc.byte_size], &s_one[0], m_scaleDesc.byte_size);
        }

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t row = 0; row < rows; row++)
        {
            for(index_t col = 0; col < cols; col++)
            {
                const auto flat_index = row * stride[0] + col * stride[1];
                const auto data_index = flat_index * m_dataDesc.byte_size;

                // Value = col mod 256 to keep values small
                float    value  = static_cast<float>(col % 256);
                uint64_t result = satConvertToType<DTYPE>(value);

                std::memcpy(&m_dataBytes[data_index], &result, m_dataDesc.byte_size);
            }
        }
    }

    template <typename DTYPE>
    void DataGenerator<DTYPE>::generate_data_checkerboard(const std::vector<index_t>& size,
                                                          const std::vector<index_t>& stride)
    {
        if(size.size() != 2)
            throw std::invalid_argument(
                "Invalid dimensions: Checkerboard data pattern is valid only for two dimensions.");

        const auto rows = size[0];
        const auto cols = size[1];

        std::vector<uint8_t> d_one(m_dataDesc.byte_size, 0x00);
        std::vector<uint8_t> d_zero(m_dataDesc.byte_size, 0x00);
        std::vector<uint8_t> s_one(m_scaleDesc.byte_size, 0x00);

        setOne<DTYPE>(s_one.data(), d_one.data(), 0, 0, m_options.forceDenorm);
        setZero<DTYPE>(s_one.data(), d_zero.data(), 0, 0);

        // Set all scales to neutral (1.0)
#pragma omp parallel for num_threads(m_num_threads)
        for(index_t i = 0; i < m_scaleDesc.array_size; i++)
        {
            std::memcpy(&m_scaleBytes[i * m_scaleDesc.byte_size], &s_one[0], m_scaleDesc.byte_size);
        }

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t row = 0; row < rows; row++)
        {
            for(index_t col = 0; col < cols; col++)
            {
                const auto flat_index = row * stride[0] + col * stride[1];
                const auto data_index = flat_index * m_dataDesc.byte_size;

                // Checkerboard: (row + col) % 2
                if((row + col) % 2 == 0)
                {
                    std::memcpy(&m_dataBytes[data_index], &d_one[0], m_dataDesc.byte_size);
                }
                else
                {
                    std::memcpy(&m_dataBytes[data_index], &d_zero[0], m_dataDesc.byte_size);
                }
            }
        }
    }

    template <typename DTYPE>
    void DataGenerator<DTYPE>::generate_data_scaled_diagonal(const std::vector<index_t>& size,
                                                             const std::vector<index_t>& stride)
    {
        if(size.size() != 2)
            throw std::invalid_argument(
                "Invalid dimensions: ScaledDiagonal data pattern is valid only for two dimensions.");

        const auto rank = std::min(size[0], size[1]);

        // Set all scales to neutral (1.0)
        std::vector<uint8_t> s_one(m_scaleDesc.byte_size, 0x00);
        std::vector<uint8_t> d_one(m_dataDesc.byte_size, 0x00);
        setOne<DTYPE>(s_one.data(), d_one.data(), 0, 0, m_options.forceDenorm);

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t i = 0; i < m_scaleDesc.array_size; i++)
        {
            std::memcpy(&m_scaleBytes[i * m_scaleDesc.byte_size], &s_one[0], m_scaleDesc.byte_size);
        }

        // Set diagonal elements to (i+1)
#pragma omp parallel for num_threads(m_num_threads)
        for(index_t i = 0; i < rank; i++)
        {
            const auto diag_index = i * stride[0] + i * stride[1];
            const auto data_index = diag_index * m_dataDesc.byte_size;

            // Value = i + 1 (so diagonal is 1, 2, 3, 4, ...)
            float    value  = static_cast<float>(i + 1);
            uint64_t result = satConvertToType<DTYPE>(value);

            std::memcpy(&m_dataBytes[data_index], &result, m_dataDesc.byte_size);
        }
    }

    template <typename DTYPE>
    void DataGenerator<DTYPE>::generate_data_trigonometric_from_float(
        const std::vector<index_t>& size)
    {
        using namespace Constants;

        // setup
        const auto dataBias          = static_cast<int32_t>(getDataBias<DTYPE>());
        const auto dataMantissaBits  = getDataMantissaBits<DTYPE>();
        const auto dataExponentBits  = getDataExponentBits<DTYPE>();
        const auto dataUnbiasedEMin  = getDataUnBiasedEMin<DTYPE>();
        const auto scaleBias         = getScaleBias<DTYPE>();
        const auto scaleUnbiasedEMin = getScaleUnBiasedEMin<DTYPE>();
        const auto min_exp = scaleUnbiasedEMin + dataUnbiasedEMin - dataMantissaBits /*subnormal*/;

        const auto block_size = (isScaled<DTYPE>() ? m_options.blockScaling : 1);

        std::uniform_real_distribution<> angle_dist(0.0, 2.0 * M_PI);

        const auto numBlocks = numScaleBlocks(block_size);

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t scale_i = 0; scale_i < numBlocks; scale_i++)
        {
            const auto            tid = omp_get_thread_num();
            const index_t         width = scaleBlockElementCount(scale_i, block_size);
            std::vector<uint64_t> temp_data((isScaled<DTYPE>() ? block_size : 0), 0);
            std::vector<uint32_t> temp_scale((isScaled<DTYPE>() ? block_size : 0), 0);

            for(index_t block_i = 0; block_i < width; block_i++)
            {
                //
                // compute index
                //
                index_t data_i = dataIndex(scale_i, block_i, block_size);

                //
                // generate random block
                //

                // generate angle between 0 and 2pi
                const auto angle = angle_dist(m_gen[tid]);

                // generate value between -1 and 1
                auto value = std::cos(angle);

                value = m_options.clampToF32 ? static_cast<float>(value) : value;

                // split input
                uint8_t  value_sign;
                uint32_t value_biased_exp;
                uint64_t value_mantissa;
                split_double(value, &value_sign, &value_biased_exp, &value_mantissa);

                const int32_t value_unbiased_exp = value_biased_exp - Constants::F64BIAS;

                // value magnitude must be less than 1;
                if(value_unbiased_exp > 0)
                    throw std::runtime_error("Internal Error");

                uint32_t scale = scaleBias;

                // set sign
                uint64_t result = value_sign ? (ONE << (dataExponentBits + dataMantissaBits)) : 0;

                // if subnormal -> return 0

                // if normal but less than representable range with scale -> return 0

                // within representable range
                if(value_unbiased_exp >= static_cast<int32_t>(min_exp))
                {
                    // subnormal
                    if(value_unbiased_exp < scaleUnbiasedEMin + dataUnbiasedEMin)
                    {
                        // set biased scale
                        scale = scaleUnbiasedEMin + scaleBias;

                        // set exponent -> biased exp = 0

                        // set mantissa (round to zero)
                        // get bits from (data_info.unBiasedEMin - 1) to (data_info.unBiasedEMin - data_info.mantissaBits)
                        //  - get bits that fit in mantissa
                        //  - set implied 1
                        //  - shift remaining exponent
                        uint64_t res_mantissa
                            = value_mantissa >> (F64MANTISSABITS + 1 - dataMantissaBits);
                        res_mantissa |= ONE << (dataMantissaBits - 1);
                        res_mantissa
                            >>= scaleUnbiasedEMin + dataUnbiasedEMin - value_unbiased_exp - 1;

                        result |= res_mantissa;
                    }
                    else
                    {
                        // set biased scale and adjust exponent s.t. exponent = 0 if possible
                        int32_t scaled_exp;
                        if(value_unbiased_exp < scaleUnbiasedEMin)
                        {
                            scale      = scaleUnbiasedEMin + scaleBias;
                            scaled_exp = value_unbiased_exp - scaleUnbiasedEMin;
                        }
                        else if(value_unbiased_exp < 0)
                        {
                            scale      = value_unbiased_exp + scaleBias;
                            scaled_exp = 0;
                        }
                        else
                        {
                            scale      = scaleBias;
                            scaled_exp = value_unbiased_exp;
                        }

                        // set exponent
                        const uint32_t result_exp = static_cast<uint32_t>(scaled_exp + dataBias);
                        result |= (result_exp & ((ONE << dataExponentBits) - 1))
                                  << dataMantissaBits;

                        // set mantissa (round to zero)
                        result |= value_mantissa >> (F64MANTISSABITS - dataMantissaBits);
                    }
                }

                if constexpr(isScaled<DTYPE>())
                {
                    temp_data[block_i] = result;
                    if constexpr(hasFullRangeScale<DTYPE>())
                        temp_scale[block_i] = scale << getScaleMantissaBits<DTYPE>();
                    else
                        temp_scale[block_i] = scale;
                }
                else
                {
                    std::memcpy(
                        &m_dataBytes[data_i * m_dataDesc.byte_size], &result, m_dataDesc.byte_size);
                }

                //
                // Compute block scale and adjust data values
                //
                if constexpr(isScaled<DTYPE>())
                {
                    if(block_i == width - 1)
                    {
                        const uint32_t block_scale
                            = dispatch_scale_block(temp_scale, temp_data, width);

                        // Write to array
                        for(index_t i = 0; i < width; i++)
                        {
                            std::memcpy(
                                &m_dataBytes[dataIndex(scale_i, i, block_size) * m_dataDesc.byte_size],
                                &temp_data[i],
                                m_dataDesc.byte_size);
                        }
                        std::memcpy(&m_scaleBytes[scale_i], &block_scale, m_scaleDesc.byte_size);
                    }
                }
            }
        }

        post_sprinkle(size, isScaled<DTYPE>() ? -Constants::F64BIAS : -Constants::F32BIAS);
    }

    template <typename DTYPE>
    void DataGenerator<DTYPE>::generate_data_normal_from_float(const std::vector<index_t>& size,
                                                               const float                 mean,
                                                               const float                 std_dev)
    {
        using namespace Constants;

        // setup
        const auto scaleBias = getScaleBias<DTYPE>();

        const auto block_size = (isScaled<DTYPE>() ? m_options.blockScaling : 1);

        // One normal distribution per thread, like m_gen: it caches a spare sample between calls,
        // so a shared one would race and mix samples across the threads' generators.
        std::vector<std::normal_distribution<>> normal_dist(
            m_num_threads, std::normal_distribution<>{mean, std_dev});

        const auto numBlocks = numScaleBlocks(block_size);

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t scale_i = 0; scale_i < numBlocks; scale_i++)
        {
            const auto            tid = omp_get_thread_num();
            const index_t         width = scaleBlockElementCount(scale_i, block_size);
            std::vector<uint64_t> temp_data((isScaled<DTYPE>() ? block_size : 0), 0);
            std::vector<uint32_t> temp_scale((isScaled<DTYPE>() ? block_size : 0), 0);

            for(index_t block_i = 0; block_i < width; block_i++)
            {
                //
                // compute index
                //
                index_t data_i = dataIndex(scale_i, block_i, block_size);

                //
                // generate random block
                //

                // generate value according to normal distribution
                auto value = normal_dist[tid](m_gen[tid]);

                value = m_options.clampToF32 ? static_cast<float>(value) : value;

                uint64_t result = satConvertToType<DTYPE>(value);
                uint32_t scale  = scaleBias;

                if constexpr(isScaled<DTYPE>())
                {
                    temp_data[block_i] = result;
                    if constexpr(hasFullRangeScale<DTYPE>())
                        temp_scale[block_i] = scale << getScaleMantissaBits<DTYPE>();
                    else
                        temp_scale[block_i] = scale;
                }
                else
                {
                    std::memcpy(
                        &m_dataBytes[data_i * m_dataDesc.byte_size], &result, m_dataDesc.byte_size);
                }

                //
                // Compute block scale and adjust data values
                //
                if constexpr(isScaled<DTYPE>())
                {
                    if(block_i == width - 1)
                    {
                        const uint32_t block_scale
                            = dispatch_scale_block(temp_scale, temp_data, width);

                        // Write to array
                        for(index_t i = 0; i < width; i++)
                        {
                            std::memcpy(
                                &m_dataBytes[dataIndex(scale_i, i, block_size) * m_dataDesc.byte_size],
                                &temp_data[i],
                                m_dataDesc.byte_size);
                        }
                        std::memcpy(&m_scaleBytes[scale_i], &block_scale, m_scaleDesc.byte_size);
                    }
                }
            }
        }
        post_sprinkle(size, isScaled<DTYPE>() ? -Constants::F64BIAS : -Constants::F32BIAS);
    }

    template <typename DTYPE>
    inline uint32_t DataGenerator<DTYPE>::scale_block_mean(const std::vector<uint32_t>& scales,
                                                           std::vector<uint64_t>&       data,
                                                           index_t                      block_size)
    {
        const auto dataBias         = static_cast<int32_t>(getDataBias<DTYPE>());
        const auto dataMantissaBits = getDataMantissaBits<DTYPE>();
        const auto dataExponentBits = getDataExponentBits<DTYPE>();
        const auto dataUnbiasedEMin = getDataUnBiasedEMin<DTYPE>();
        const auto dataHasInf       = getDataHasInf<DTYPE>();
        const auto dataHasNan       = getDataHasNan<DTYPE>();

        if constexpr(hasFullRangeScale<DTYPE>())
        {
            using scaleInfo = scale_info_t<DTYPE>;

            // Runs once per scale block: reuse the cached candidate list rather than
            // re-enumerating (and heap-allocating) it for every block.
            auto const& scale_candidates = finiteNonzeroScaleBytes<scaleInfo>();

            double  avg_scale = 0.0;
            index_t n         = 0;
            for(index_t i = 0; i < static_cast<index_t>(block_size); i++)
            {
                auto s = scales[i];
                auto d = data[i];

                const auto ref = toDouble<DTYPE>(
                    reinterpret_cast<uint8_t*>(&s), reinterpret_cast<uint8_t*>(&d), 0, 0);
                if(std::isfinite(ref) && ref != 0.0)
                {
                    avg_scale += getScaleValue<scaleInfo>(static_cast<uint8_t>(s));
                    n++;
                }
            }

            const uint8_t block_scale
                = n == 0 ? static_cast<uint8_t>(getScaleBias<DTYPE>()
                                                << getScaleMantissaBits<DTYPE>())
                         : nearestFiniteScaleByte<scaleInfo>(avg_scale / n, scale_candidates);
            const double block_scale_value = getScaleValue<scaleInfo>(block_scale);

            for(index_t i = 0; i < static_cast<index_t>(block_size); i++)
            {
                auto s = scales[i];
                auto d = data[i];

                const auto ref = toDouble<DTYPE>(
                    reinterpret_cast<uint8_t*>(&s), reinterpret_cast<uint8_t*>(&d), 0, 0);
                if(std::isnan(ref))
                {
                    if(!m_options.includeNaN)
                        throw std::runtime_error("Internal Error");
                    setNaN<DTYPE>(
                        reinterpret_cast<uint8_t*>(&s), reinterpret_cast<uint8_t*>(&d), 0, 0);
                }
                else if(std::isinf(ref))
                {
                    if(!m_options.includeInf)
                        throw std::runtime_error("Internal Error");
                    setInf<DTYPE>(
                        reinterpret_cast<uint8_t*>(&s), reinterpret_cast<uint8_t*>(&d), 0, 0);
                }
                else if(ref == 0.0)
                {
                    setZero<DTYPE>(
                        reinterpret_cast<uint8_t*>(&s), reinterpret_cast<uint8_t*>(&d), 0, 0);
                }
                else
                {
                    d = satConvertToType<DTYPE>(static_cast<float>(ref / block_scale_value));
                }

                data[i] = d;
            }

            return block_scale;
        }

        //
        // compute block scale
        //
        double  avg_scale = 0.0;
        index_t n         = 0;
        for(index_t i = 0; i < static_cast<index_t>(block_size); i++)
        {
            auto s = scales[i];
            auto d = data[i];

            // if NaN || Inf || Zero
            if(!isNaN<DTYPE>(reinterpret_cast<uint8_t*>(&s), reinterpret_cast<uint8_t*>(&d), 0, 0)
               && !isInf<DTYPE>(
                   reinterpret_cast<uint8_t*>(&s), reinterpret_cast<uint8_t*>(&d), 0, 0)
               && !isZero<DTYPE>(
                   reinterpret_cast<uint8_t*>(&s), reinterpret_cast<uint8_t*>(&d), 0, 0))
            {
                avg_scale += s;
                n++;
            }
        }

        uint32_t block_scale
            = n == 0 ? static_cast<uint32_t>(getScaleBias<DTYPE>()) : std::round(avg_scale / n);

        //
        // adjust data
        //
        for(index_t i = 0; i < static_cast<index_t>(block_size); i++)
        {
            auto s = scales[i];
            auto d = data[i];

            // if NaN || Inf || Zero
            if(isNaN<DTYPE>(reinterpret_cast<uint8_t*>(&s), reinterpret_cast<uint8_t*>(&d), 0, 0))
            {
                if(!m_options.includeNaN /* Nan should not be generated */)
                    throw std::runtime_error("Internal Error");
                setNaN<DTYPE>(reinterpret_cast<uint8_t*>(&s), reinterpret_cast<uint8_t*>(&d), 0, 0);
            }
            else if(isInf<DTYPE>(
                        reinterpret_cast<uint8_t*>(&s), reinterpret_cast<uint8_t*>(&d), 0, 0))
            {
                if(!m_options.includeInf /* Inf should not be generated */)
                    throw std::runtime_error("Internal Error");
                setInf<DTYPE>(reinterpret_cast<uint8_t*>(&s), reinterpret_cast<uint8_t*>(&d), 0, 0);
            }
            else if(isZero<DTYPE>(
                        reinterpret_cast<uint8_t*>(&s), reinterpret_cast<uint8_t*>(&d), 0, 0))
            {
                setZero<DTYPE>(
                    reinterpret_cast<uint8_t*>(&s), reinterpret_cast<uint8_t*>(&d), 0, 0);
            }
            else
            {
                int32_t adjusted_s
                    = getExponentValue(d, dataMantissaBits, dataExponentBits) - dataBias;
                adjusted_s += s - block_scale;

                int32_t min_exp = dataUnbiasedEMin - dataMantissaBits;

                if(adjusted_s >= min_exp)
                {
                    // reference max normal
                    uint64_t max_normal;
                    setDataMax<DTYPE>(reinterpret_cast<uint8_t*>(&max_normal), 0);
                    double ref_max_normal
                        = toDouble<DTYPE>(reinterpret_cast<uint8_t*>(&block_scale),
                                          reinterpret_cast<uint8_t*>(&max_normal),
                                          0,
                                          0);
                    double ref_value = std::abs(toDouble<DTYPE>(
                        reinterpret_cast<uint8_t*>(&s), reinterpret_cast<uint8_t*>(&d), 0, 0));

                    // subnormal
                    if(adjusted_s < dataUnbiasedEMin)
                    {
                        // calc mantissa
                        uint64_t res_mantissa = (d & ((ONE << dataMantissaBits) - 1)) >> 1;
                        res_mantissa |= ONE << (dataMantissaBits - 1);
                        res_mantissa >>= dataUnbiasedEMin - adjusted_s - 1;

                        // set exponent and reset mantissa
                        d &= ~((ONE << (dataExponentBits + dataMantissaBits)) - 1);

                        // set mantissa
                        d |= res_mantissa;
                    }
                    // normal
                    else if(ref_value <= ref_max_normal)
                    {
                        // set exponent
                        const uint32_t result_exp = static_cast<uint32_t>(adjusted_s + dataBias);

                        const uint64_t mask = (ONE << dataExponentBits) - 1;

                        d &= ~(mask << dataMantissaBits);
                        d |= (result_exp & mask) << dataMantissaBits;
                    }
                    // overflow
                    else
                    {
                        const auto sign = d & (ONE << (dataExponentBits + dataMantissaBits));

                        if(m_options.includeInf && dataHasInf)
                        {
                            setInf<DTYPE>(reinterpret_cast<uint8_t*>(&s),
                                          reinterpret_cast<uint8_t*>(&d),
                                          0,
                                          0);
                        }
                        else if(m_options.includeNaN && dataHasNan)
                        {
                            setNaN<DTYPE>(reinterpret_cast<uint8_t*>(&s),
                                          reinterpret_cast<uint8_t*>(&d),
                                          0,
                                          0);
                        }
                        else
                        {
                            setDataMax<DTYPE>(reinterpret_cast<uint8_t*>(&d), 0);
                        }

                        d = sign | (d & ~(ONE << (dataExponentBits + dataMantissaBits)));
                    }
                }
                else
                {
                    setZero<DTYPE>(
                        reinterpret_cast<uint8_t*>(&s), reinterpret_cast<uint8_t*>(&d), 0, 0);
                }
            }

            data[i] = d;
        }

        return static_cast<uint32_t>(block_scale) << getScaleMantissaBits<DTYPE>();
    }

    template <typename DTYPE>
    uint32_t DataGenerator<DTYPE>::dispatch_scale_block(const std::vector<uint32_t>& scales,
                                                        std::vector<uint64_t>&       data,
                                                        index_t                      block_size)
    {
        switch(m_options.scaling)
        {
        case Mean:
            return scale_block_mean(scales, data, block_size);
        }

        return 0;
    }

    template <typename DTYPE>
    void DataGenerator<DTYPE>::post_sprinkle(const std::vector<index_t>& size,
                                             int32_t                     unbiased_min_exp)
    {
        const auto block_size = (isScaled<DTYPE>() ? m_options.blockScaling : 1);

        dimension_iterator ditr(size);

        bool do_nan = m_options.includeNaN;
        bool do_inf = m_options.includeInf;
        bool do_sbn = m_options.forceDenorm;

        if(!do_nan && !do_inf && !do_sbn)
        {
            return;
        }

        const index_t clmp_block_size
            = std::clamp(block_size, {SPRINKLE_BLOCK_MIN}, SPRINKLE_BLOCK_MAX);
        const auto numClmpBlocks = m_dataDesc.array_size / clmp_block_size;

#pragma omp parallel for num_threads(m_num_threads)
        for(index_t clmp_i = 0; clmp_i < numClmpBlocks; clmp_i++)
        {
            const auto                      tid = omp_get_thread_num();
            uint8_t                         temp_scale;
            std::uniform_int_distribution<> idx_dist(0, clmp_block_size - 1);

            //
            // For each block or collection of contiguous elements:
            //  - select a random element to set to NaN if applicable.
            //  - select a random element to set to Inf if applicable.
            //  - select a random element to set to a denorm if applicable and possible.
            //
            bool has_nan [[maybe_unused]] = false;
            bool has_inf [[maybe_unused]] = false;
            bool has_sbn                  = false;

            std::vector<bool> marked(clmp_block_size);
            index_t           marked_count = 0;
            index_t           block_data_i = 0;

            for(index_t clmp_block_i = 0; clmp_block_i < clmp_block_size; clmp_block_i++)
            {
                const auto data_i  = clmp_i * clmp_block_size + clmp_block_i;
                index_t    scale_i = scaleIndexForData(data_i, block_size);

                // reset
                if(clmp_block_i == 0)
                {
                    has_nan = !do_nan;
                    has_inf = !do_inf;
                    has_sbn = !do_sbn;

                    std::fill(marked.begin(), marked.end(), false);
                    marked_count = 0;
                    block_data_i = data_i;
                }

                // mark values of importance
                if(!has_nan)
                {
                    has_nan
                        = isNaN<DTYPE>(m_scaleBytes.data(), m_dataBytes.data(), scale_i, data_i);

                    if(has_nan)
                    {
                        marked[clmp_block_i] = true;
                        marked_count++;
                    }
                }
                if(!has_inf)
                {
                    has_inf
                        = isInf<DTYPE>(m_scaleBytes.data(), m_dataBytes.data(), scale_i, data_i);

                    if(has_inf)
                    {
                        marked[clmp_block_i] = true;
                        marked_count++;
                    }
                }
                if(!has_sbn)
                {
                    has_sbn = isSubnorm<DTYPE>(m_dataBytes.data(), data_i);

                    if(has_sbn)
                    {
                        marked[clmp_block_i] = true;
                        marked_count++;
                    }
                }

                // fill block with values
                if(clmp_block_i == clmp_block_size - 1)
                {
                    if(!has_nan && clmp_block_size > marked_count)
                    {
                        auto target = static_cast<index_t>(idx_dist(m_gen[tid]));

                        while(marked[target])
                            target = (target + 1) % clmp_block_size;

                        setNaN<DTYPE>(&temp_scale, m_dataBytes.data(), 0, block_data_i + target);

                        marked[target] = true;
                        marked_count++;
                    }
                    if(!has_inf && clmp_block_size > marked_count)
                    {
                        auto target = static_cast<index_t>(idx_dist(m_gen[tid]));

                        while(marked[target])
                            target = (target + 1) % clmp_block_size;

                        setInf<DTYPE>(&temp_scale, m_dataBytes.data(), 0, block_data_i + target);

                        marked[target] = true;
                        marked_count++;
                    }
                    if(!has_sbn && clmp_block_size > marked_count)
                    {
                        auto target = static_cast<index_t>(idx_dist(m_gen[tid]));
                        while(marked[target])
                            target = (target + 1) % clmp_block_size;
                        const auto target_data_i  = block_data_i + target;
                        const auto target_scale_i = scaleIndexForData(target_data_i, block_size);

                        // get scale
                        uint32_t stored_scale = 0;
                        if constexpr(isScaled<DTYPE>())
                            std::memcpy(&stored_scale,
                                        &m_scaleBytes[target_scale_i * m_scaleDesc.byte_size],
                                        m_scaleDesc.byte_size);

                        int32_t exp_bound = 0;
                        if constexpr(hasFullRangeScale<DTYPE>())
                        {
                            using scaleInfo       = scale_info_t<DTYPE>;
                            const auto scaleValue = getScaleValue<scaleInfo>(
                                static_cast<uint8_t>(stored_scale));
                            if(!std::isfinite(scaleValue) || scaleValue <= 0.0)
                                continue;
                            exp_bound = static_cast<int32_t>(std::floor(std::log2(scaleValue)))
                                        + getDataUnBiasedEMin<DTYPE>();
                        }
                        else
                        {
                            int32_t unbiased_scale
                                = static_cast<int32_t>(stored_scale >> getScaleMantissaBits<DTYPE>())
                                  - getScaleBias<DTYPE>();
                            exp_bound = unbiased_scale + getDataUnBiasedEMin<DTYPE>();
                        }

                        if(unbiased_min_exp < exp_bound)
                        {
                            const auto dataMantissaBits = getDataMantissaBits<DTYPE>();
                            // get sign
                            uint64_t result = 0;
                            std::memcpy(&result,
                                        &m_dataBytes[target_data_i * m_dataDesc.byte_size],
                                        m_dataDesc.byte_size);
                            result &= (ONE << (dataMantissaBits + getDataExponentBits<DTYPE>()));

                            // generate mantissa
                            uint64_t mantissa = 0;

                            uint64_t mantissa_dist_min = 1;
                            uint64_t mantissa_dist_max = (ONE << dataMantissaBits) - 1;

                            if(unbiased_min_exp
                               > (exp_bound - static_cast<int32_t>(dataMantissaBits)))
                            {
                                mantissa_dist_min = ONE << (static_cast<int32_t>(dataMantissaBits)
                                                            + unbiased_min_exp - exp_bound);
                            }

                            std::uniform_int_distribution<> man_dist(mantissa_dist_min,
                                                                     mantissa_dist_max);

                            mantissa = man_dist(m_gen[tid]);

                            // assemble result
                            result |= mantissa;
                            std::memcpy(&m_dataBytes[target_data_i * m_dataDesc.byte_size],
                                        &result,
                                        m_dataDesc.byte_size);

                            marked[target] = true;
                            marked_count++;
                        }
                    }
                }
            }
        }
    }
}
