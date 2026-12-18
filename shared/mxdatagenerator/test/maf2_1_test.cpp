// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Maf2_1: data x ~ U[-1, 1] rounded to the element format at a scale of one; E8M0 block scales
// 2^e with e uniform over [-127, 0], other scale formats U[0, 1] rounded to the scale format;
// drawn per block in the mxDataGenerator thread layout.

#include <mxDataGenerator/DataGenerator.hpp>

#include <gtest/gtest.h>

#include <omp.h>

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <map>
#include <random>
#include <set>
#include <vector>

namespace
{
    using namespace DGen;

    template <typename DT>
    class Maf2_1Test : public ::testing::Test
    {
    };

    using Maf2_1Types = ::testing::Types<ocp_e4m3_mxfp8,
                                         ocp_e5m2_mxfp8,
                                         ocp_e2m3_mxfp6,
                                         ocp_e3m2_mxfp6,
                                         ocp_e2m1_mxfp4,
                                         ocp_e2m1_mxfp4_e4m3,
                                         ocp_e2m1_mxfp4_e5m3>;
    TYPED_TEST_SUITE(Maf2_1Test, Maf2_1Types);

    DataGeneratorOptions maf2_1Options(index_t blockSize)
    {
        DataGeneratorOptions opts;
        opts.initMode     = DataInitMode(Maf2_1{});
        opts.blockScaling = blockSize;
        return opts;
    }

    template <typename DT>
    uint8_t scaleOneByte()
    {
        uint8_t scale[1] = {0};
        uint8_t data[1]  = {0};
        setOne<DT>(scale, data, 0, 0, false);
        return scale[0];
    }

    template <typename DT>
    uint8_t signBitOf()
    {
        return static_cast<uint8_t>(1u << (DT::dataInfo.exponentBits + DT::dataInfo.mantissaBits));
    }

    template <typename DT>
    double decode(uint8_t scale, uint8_t code)
    {
        return toDouble<DT>(&scale, &code, 0, 0);
    }

    // Chi-square of observed against expected counts over the same keys, pooling neighbouring
    // bins until each pooled expected count is at least 5.
    template <typename K>
    double pooledChi2(std::map<K, double> const& expected, std::map<K, double>& observed)
    {
        double chi2 = 0, eAcc = 0, oAcc = 0;
        for(auto const& [key, e] : expected)
        {
            eAcc += e;
            oAcc += observed[key];
            if(eAcc >= 5)
            {
                chi2 += (oAcc - eAcc) * (oAcc - eAcc) / eAcc;
                eAcc = oAcc = 0;
            }
        }
        return chi2;
    }

    // Size of the team OpenMP starts for a request of `requested` threads (fewer under
    // OMP_THREAD_LIMIT).
    int teamSize(int requested)
    {
        int n = 0;
#pragma omp parallel num_threads(requested)
#pragma omp single
        n = omp_get_num_threads();
        return n;
    }

    // The calls run under `mode` in a function the compiler cannot inline, so it cannot move
    // the arithmetic across fesetround; volatile keeps the inputs from being folded.
    [[gnu::noinline]] std::vector<uint8_t>
        pow2BytesNoInline(double lo, double hi, std::vector<std::pair<double, uint8_t>> const& t)
    {
        volatile double vlo = lo, vhi = hi;
        return maf2_1PowerOfTwoScaleBytes(vlo, vhi, t);
    }

    [[gnu::noinline]] std::vector<int> roundHalfEvenNoInline(std::vector<double> const& xs)
    {
        std::vector<int> r;
        for(volatile double x : xs)
            r.push_back(maf2_1RoundHalfEven(x));
        return r;
    }

    std::vector<uint8_t> pow2ScaleBytesUnder(int                                            mode,
                                             double                                         lo,
                                             double                                         hi,
                                             std::vector<std::pair<double, uint8_t>> const& t)
    {
        std::fesetround(mode);
        auto r = pow2BytesNoInline(lo, hi, t);
        std::fesetround(FE_TONEAREST);
        return r;
    }

    std::vector<int> roundHalfEvenUnder(int mode, std::vector<double> const& xs)
    {
        std::fesetround(mode);
        auto r = roundHalfEvenNoInline(xs);
        std::fesetround(FE_TONEAREST);
        return r;
    }

    // Length of [lo, hi) ∩ [a, b).
    double overlap(double lo, double hi, double a, double b)
    {
        return std::max(0.0, std::min(hi, b) - std::max(lo, a));
    }

    TEST(Maf2_1Mode, ToStringAndEquality)
    {
        EXPECT_EQ(toString(DataInitMode(Maf2_1{})),
                  "DataInitMode(Maf2_1(data U[-1.000000, 1.000000], scale U[0.000000, 1.000000]))");
        EXPECT_TRUE(dataInitModesEqual(Maf2_1{}, Maf2_1{-1.0, 1.0, 0.0, 1.0}));
        EXPECT_FALSE(dataInitModesEqual(Maf2_1{}, Maf2_0{}));
        EXPECT_FALSE(dataInitModesEqual(Maf2_1{}, Maf2_1{-4.0, 4.0}));
        // These print identically but draw from 128 and 31 E8M0 scales: the bounds are
        // compared, not the printed text.
        const Maf2_1 tiny{-1.0, 1.0, std::ldexp(1.0, -30), 1.0};
        EXPECT_EQ(toString(DataInitMode(tiny)), toString(DataInitMode(Maf2_1{})));
        EXPECT_FALSE(dataInitModesEqual(Maf2_1{}, tiny));
        EXPECT_FALSE(dataInitModesEqual(Maf2_1{}, Maf2_1{-1.0, 1.0 + 1e-9}));
        EXPECT_TRUE(dataInitModesEqual(tiny, tiny));
        EXPECT_FALSE(isRandomLikeDataInitMode(Maf2_1{}));
    }

    // Exponents round to nearest with ties to even, in every rounding mode.
    TEST(Maf2_1Mode, RoundHalfEvenIgnoresRoundingMode)
    {
        // In (-0.5, 0) x - floor(x) is inexact; it must still round up to 0.
        const double              nearTie = -0.5 + std::ldexp(1.0, -60);
        const std::vector<double> x{-2.5, -1.74, -1.5, -0.5, nearTie, -0.3, 0.5, 1.5, 2.32, 2.5};
        const std::vector<int>    expected{-2, -2, -2, 0, 0, 0, 0, 2, 2, 2};
        for(int mode : {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO})
        {
            EXPECT_EQ(roundHalfEvenUnder(mode, x), expected) << "mode=" << mode;
            EXPECT_EQ(roundHalfEvenUnder(mode, {100.5, 101.5}), (std::vector<int>{100, 102}));
        }
    }

    // E8M0 scales are drawn over the exponents round(log2(lo)) .. round(log2(hi)), with lo raised
    // to the smallest scale (2^-127) and both ends clamped to the format.
    TEST(Maf2_1Mode, PowerOfTwoScaleBytes)
    {
        const auto scales = sortedFiniteScales<ocp_e4m3_mxfp8>();
        const auto unit   = maf2_1PowerOfTwoScaleBytes(0.0, 1.0, scales);
        ASSERT_EQ(unit.size(), 128u);
        for(int e = -127; e <= 0; ++e)
            EXPECT_EQ(unit[e + 127], e + 127) << "e=" << e;

        // log2(0.3) = -1.74 -> -2, log2(5) = 2.32 -> 2.
        EXPECT_EQ(maf2_1PowerOfTwoScaleBytes(0.3, 5.0, scales),
                  (std::vector<uint8_t>{125, 126, 127, 128, 129}));
        // The caller's rounding mode does not change the set (FE_UPWARD gave 126 .. 130 under
        // std::nearbyint).
        for(int mode : {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO})
        {
            const auto bytes = pow2ScaleBytesUnder(mode, 0.3, 5.0, scales);
            EXPECT_EQ(bytes, (std::vector<uint8_t>{125, 126, 127, 128, 129})) << "mode=" << mode;
        }
        // Saturates at 2^127 (byte 254).
        const auto wide = maf2_1PowerOfTwoScaleBytes(0.0, 1e300, scales);
        EXPECT_EQ(wide.size(), 255u);
        EXPECT_EQ(wide.back(), 254);
        // UE4M3 has a zero scale, whose log2 is -inf: refused rather than converted to int.
        EXPECT_THROW(
            maf2_1PowerOfTwoScaleBytes(0.0, 1.0, sortedFiniteScales<ocp_e2m1_mxfp4_e4m3>()),
            std::invalid_argument);
    }

    // FP4 E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 are codes 0..7; ties go to the even code.
    TEST(Maf2_1Mode, Fp4ElementCodeRoundsToNearestEvenAndSaturates)
    {
        const uint8_t one        = scaleOneByte<ocp_e2m1_mxfp4>();
        const auto    magnitudes = sortedNonNegativeCodes<ocp_e2m1_mxfp4>(one, 0x8);
        ASSERT_EQ(magnitudes.size(), 8u);
        auto code = [&](double x) { return maf2_0ElementCode(x, magnitudes, 0x8); };
        EXPECT_EQ(code(0.1), 0x0);
        EXPECT_EQ(code(-0.1), 0x8); // -0
        EXPECT_EQ(code(0.25), 0x0); // tie 0 / 0.5 -> 0
        EXPECT_EQ(code(0.3), 0x1);
        EXPECT_EQ(code(0.75), 0x2); // tie 0.5 / 1 -> 1
        EXPECT_EQ(code(-0.9), 0xA);
        EXPECT_EQ(code(5.0), 0x6); // tie 4 / 6 -> 4
        EXPECT_EQ(code(100.0), 0x7); // saturates at 6
    }

    TEST(Maf2_1Mode, UnscaledTypesThrow)
    {
        EXPECT_THROW(DataGenerator<f32>().generate({16}, {1}, maf2_1Options(1)),
                     std::invalid_argument);
        EXPECT_THROW(DataGenerator<fp16>().generate({16}, {1}, maf2_1Options(1)),
                     std::invalid_argument);
        EXPECT_THROW(DataGenerator<bf16>().generate({16}, {1}, maf2_1Options(1)),
                     std::invalid_argument);
    }

    TEST(Maf2_1Mode, InvalidRangesThrow)
    {
        auto run = [](Maf2_1 mode) {
            DataGeneratorOptions opts;
            opts.initMode     = DataInitMode(mode);
            opts.blockScaling = 32;
            DataGenerator<ocp_e4m3_mxfp8>().generate({32}, {1}, opts);
        };
        EXPECT_THROW(run(Maf2_1{1.0, -1.0}), std::invalid_argument);
        EXPECT_THROW(run(Maf2_1{-1.0, INFINITY}), std::invalid_argument);
        // Finite bounds whose span overflows.
        EXPECT_THROW(run(Maf2_1{-1e308, 1e308}), std::invalid_argument);
        EXPECT_THROW(run(Maf2_1{-1.0, 1.0, -0.5, 1.0}), std::invalid_argument);
        EXPECT_THROW(run(Maf2_1{-1.0, 1.0, 1.0, 1.0}), std::invalid_argument);
    }

    // A buffer that ends partway through a run is padded to whole runs, so every element has a
    // scale: sizes {32, 3}, strides {1, 48}, block 16 is 144 elements, 4.5 runs of 32, and gets
    // 160 elements and 10 scales internally; the getters still return the 144 elements of the
    // layout and the 9 scales they use. Each logical block keeps one scale of its own.
    TEST(Maf2_1Mode, PartialLastRunIsPadded)
    {
        DataGenerator<ocp_e4m3_mxfp8> dgen;
        ASSERT_NO_THROW(dgen.generate({32, 3}, {1, 48}, maf2_1Options(16)));
        EXPECT_EQ(dgen.getDataBytes().size(), 144u);
        EXPECT_EQ(dgen.getScaleBytes().size(), 9u);
        EXPECT_EQ(dgen.numScaleBlocks(), 9u);
        EXPECT_EQ(dgen.getReferenceFloat().size(), 144u);
        EXPECT_EQ(dgen.getReferenceDouble().size(), 144u);
        for(float v : dgen.getReferenceFloat())
            EXPECT_TRUE(std::isfinite(v));
        std::set<index_t> seen;
        for(index_t r = 0; r < 3; r++)
            for(index_t b = 0; b < 2; b++)
            {
                const index_t first = dgen.scaleIndexForData(r * 48 + b * 16);
                for(index_t i = 1; i < 16; i++)
                    ASSERT_EQ(dgen.scaleIndexForData(r * 48 + b * 16 + i), first);
                EXPECT_LT(first, 9u);
                EXPECT_TRUE(seen.insert(first).second) << "row " << r << " block " << b;
            }
        // Rows that are not whole blocks: a trailing size-1 dimension with stride 10 pads the
        // 10-element buffer to two runs of 6 internally; scale 3 covers only padding.
        DataGenerator<ocp_e4m3_mxfp8> one;
        ASSERT_NO_THROW(one.generate({6, 1}, {1, 10}, maf2_1Options(4)));
        EXPECT_EQ(one.getDataBytes().size(), 10u);
        EXPECT_EQ(one.getScaleBytes().size(), 3u);
        EXPECT_EQ(one.numScaleBlocks(), 3u);
        // Scale 2 covers offsets 6..9 of the 10 returned; scale 1 is the partial block 4..5.
        EXPECT_EQ(one.scaleBlockElementCount(1), 2u);
        EXPECT_EQ(one.scaleBlockElementCount(2), 4u);
        // A block that runs into the padding is cut at the returned data: sizes {32, 1}, strides
        // {1, 40}, block 16 return 40 elements, and scale 2 (offsets 32..47) keeps 8 of them.
        DataGenerator<ocp_e4m3_mxfp8> cut;
        ASSERT_NO_THROW(cut.generate({32, 1}, {1, 40}, maf2_1Options(16)));
        ASSERT_EQ(cut.numScaleBlocks(), 3u);
        EXPECT_EQ(cut.scaleBlockElementCount(2), 8u);
        for(index_t s = 0; s < cut.numScaleBlocks(); s++)
            for(index_t b = 0; b < cut.scaleBlockElementCount(s); b++)
                EXPECT_LT(cut.dataIndex(s, b), cut.getDataBytes().size());
    }

    // The buffer of sizes {6, 6}, strides {1, 7} is 42 = 7 runs of 6, but row 1 starts at offset
    // 7, mid-run, so offsets 7 and 8 (one logical block) would get different scales. Strides
    // that are not a multiple of the contiguous dimension are rejected, in any dimension.
    TEST(Maf2_1Mode, RowStartingMidRunThrows)
    {
        EXPECT_THROW(DataGenerator<ocp_e4m3_mxfp8>().generate({6, 6}, {1, 7}, maf2_1Options(2)),
                     std::invalid_argument);
        // A middle dimension: the buffer (32) is a whole number of runs of 4, but stride 5 is not.
        EXPECT_THROW(
            DataGenerator<ocp_e4m3_mxfp8>().generate({4, 3, 2}, {1, 5, 16}, maf2_1Options(2)),
            std::invalid_argument);
        // Contiguous dimension listed last.
        EXPECT_THROW(DataGenerator<ocp_e4m3_mxfp8>().generate({6, 6}, {7, 1}, maf2_1Options(2)),
                     std::invalid_argument);
    }

    // Strides that are not nested: the buffer is the largest stride times its size (18 * 2 = 36),
    // but the last element is at 5 + 2 * 12 + 1 * 18 = 47, beyond it.
    TEST(Maf2_1Mode, NonNestedStridesThrow)
    {
        EXPECT_THROW(
            DataGenerator<ocp_e4m3_mxfp8>().generate({6, 3, 2}, {1, 12, 18}, maf2_1Options(2)),
            std::invalid_argument);
        // Block-aligned strides whose dimensions overlap: (16, 0, 0) and (0, 1, 0) share offset
        // 16, and in the second layout (0, 2, 0, 0) and (0, 0, 1, 0) share offset 4.
        EXPECT_THROW(
            DataGenerator<ocp_e4m3_mxfp8>().generate({32, 4, 2}, {1, 16, 128}, maf2_1Options(16)),
            std::invalid_argument);
        EXPECT_THROW(DataGenerator<ocp_e4m3_mxfp8>().generate(
                         {2, 3, 2, 2}, {1, 2, 4, 100}, maf2_1Options(2)),
                     std::invalid_argument);
        // A trailing size-1 dimension sizes the buffer at 64 elements; the last one is at 127.
        EXPECT_THROW(
            DataGenerator<ocp_e4m3_mxfp8>().generate({32, 4, 1}, {1, 32, 64}, maf2_1Options(16)),
            std::invalid_argument);
    }

    // Sizes whose buffer or last offset overflows index_t are rejected before anything is
    // allocated (2^62 * 4 would wrap to an empty buffer).
    TEST(Maf2_1Mode, OverflowingLayoutThrows)
    {
        const index_t big = index_t(1) << 62;
        EXPECT_THROW(DataGenerator<ocp_e4m3_mxfp8>().generate({1, 4}, {1, big}, maf2_1Options(2)),
                     std::invalid_argument);
        // Sorted by stride; the offset of the last element, 2 * 2^63, overflows.
        EXPECT_THROW(maf2_1CheckLayout({1, 3, 1}, {1, index_t(1) << 63, index_t(1) << 63}, 2),
                     std::invalid_argument);
        // Padding the buffer (2^64 - 2) up to a whole run of 4 overflows.
        EXPECT_THROW(maf2_1CheckLayout({4, 1}, {1, ~index_t(0) - 1}, 2), std::invalid_argument);
        EXPECT_NO_THROW(maf2_1CheckLayout({6, 6}, {1, 12}, 2));
    }

    // Padded leading dimensions that are a multiple of the contiguous dimension keep every row
    // on a run boundary, so they are accepted.
    TEST(Maf2_1Mode, PaddedLeadingDimensionMultipleIsAccepted)
    {
        EXPECT_NO_THROW(
            DataGenerator<ocp_e4m3_mxfp8>().generate({6, 6}, {1, 12}, maf2_1Options(2)));
        EXPECT_NO_THROW(
            DataGenerator<ocp_e4m3_mxfp8>().generate({4, 3, 2}, {1, 8, 32}, maf2_1Options(2)));
        EXPECT_NO_THROW(
            DataGenerator<ocp_e4m3_mxfp8>().generate({6, 6}, {12, 1}, maf2_1Options(2)));
        // A size-1 dimension below the largest stride may have any stride.
        EXPECT_NO_THROW(
            DataGenerator<ocp_e4m3_mxfp8>().generate({6, 1, 2}, {1, 5, 6}, maf2_1Options(2)));
    }

    // Rows 32 wide hold two whole 16-element blocks, so a leading dimension of 48 (a multiple of
    // the block size, not of the row) keeps every logical block on one scale.
    TEST(Maf2_1Mode, BlockAlignedStridesAreAccepted)
    {
        DataGenerator<ocp_e4m3_mxfp8> dgen;
        ASSERT_NO_THROW(dgen.generate({32, 32}, {1, 48}, maf2_1Options(16)));
        std::set<index_t> seen;
        for(index_t r = 0; r < 32; r++)
            for(index_t b = 0; b < 2; b++)
            {
                const index_t first = dgen.scaleIndexForData(r * 48 + b * 16);
                for(index_t i = 1; i < 16; i++)
                    ASSERT_EQ(dgen.scaleIndexForData(r * 48 + b * 16 + i), first)
                        << "row " << r << " block " << b;
                EXPECT_TRUE(seen.insert(first).second) << "row " << r << " block " << b;
            }
        // A row that is not a whole number of blocks still needs whole-row strides: rows 6 wide
        // with block 4 end in a partial block.
        EXPECT_THROW(DataGenerator<ocp_e4m3_mxfp8>().generate({6, 6}, {1, 8}, maf2_1Options(4)),
                     std::invalid_argument);
        EXPECT_NO_THROW(
            DataGenerator<ocp_e4m3_mxfp8>().generate({6, 6}, {1, 12}, maf2_1Options(4)));
    }

    TYPED_TEST(Maf2_1Test, DeterministicPerSeed)
    {
        auto gen = [](uint32_t seed) {
            DataGenerator<TypeParam> dgen;
            dgen.setSeed(seed);
            dgen.generate({64, 48}, {1, 64}, maf2_1Options(32));
            return std::make_pair(dgen.getDataBytes(), dgen.getScaleBytes());
        };
        const auto a = gen(1713573849);
        const auto b = gen(1713573849);
        const auto c = gen(1713573850);
        EXPECT_EQ(a.first, b.first);
        EXPECT_EQ(a.second, b.second);
        EXPECT_NE(a.first, c.first);
    }

    // The bytes follow the mxDataGenerator thread layout exactly: T threads (the team OpenMP
    // gives a request for min(32, max threads), so fewer under OMP_THREAD_LIMIT), thread t
    // uses mt19937(seed + t) over a static contiguous range of blocks, and each block draws its
    // scale, then its elements in order. Covers tail blocks (40 = 2*16 + 8).
    TYPED_TEST(Maf2_1Test, MatchesSerialThreadLayout)
    {
        // Restore the thread count and dynamic setting even when an ASSERT returns early.
        struct RestoreThreads
        {
            int n;
            int dynamic;
            ~RestoreThreads()
            {
                omp_set_num_threads(n);
                omp_set_dynamic(dynamic);
            }
        } restore{omp_get_max_threads(), omp_get_dynamic()};
        // Dynamic teams (OMP_DYNAMIC=true) may size the generator's region differently from
        // teamSize's.
        omp_set_dynamic(0);
        for(int threads : {1, 7, 32})
        {
            omp_set_num_threads(threads);
            const uint32_t           seed = 1234;
            const index_t            bs   = 16;
            DataGenerator<TypeParam> dgen;
            dgen.setSeed(seed);
            dgen.generate({40, 37}, {1, 40}, maf2_1Options(bs));

            const int      T          = teamSize(std::min(32, threads));
            const auto     numBlocks  = dgen.numScaleBlocks();
            const uint8_t  one        = scaleOneByte<TypeParam>();
            const uint8_t  signBit    = signBitOf<TypeParam>();
            const auto     magnitudes = sortedNonNegativeCodes<TypeParam>(one, signBit);
            const auto     table      = sortedFiniteScales<TypeParam>();
            constexpr bool isE8M0     = scale_info_t<TypeParam>::mantissaBits == 0;
            const auto     pow2
                = isE8M0 ? maf2_1PowerOfTwoScaleBytes(0.0, 1.0, table) : std::vector<uint8_t>{};

            std::vector<uint8_t> scales(numBlocks);
            std::vector<uint8_t> data(40 * 37);
            const index_t        q = numBlocks / T, r = numBlocks % T;
            for(int t = 0; t < T; ++t)
            {
                std::mt19937                           g(seed + t);
                std::uniform_real_distribution<double> dataDist(-1.0, 1.0);
                std::uniform_real_distribution<double> scaleDist(0.0, 1.0);
                std::uniform_int_distribution<size_t>  pow2Dist(0,
                                                               pow2.empty() ? 0 : pow2.size() - 1);
                const index_t                          b0 = t * q + std::min<index_t>(t, r);
                const index_t b1 = b0 + q + (static_cast<index_t>(t) < r ? 1 : 0);
                for(index_t s = b0; s < b1; ++s)
                {
                    scales[s]
                        = isE8M0 ? pow2[pow2Dist(g)] : nearestScaleByteRne(table, scaleDist(g));
                    for(index_t i = 0; i < dgen.scaleBlockElementCount(s); ++i)
                        data[dgen.dataIndex(s, i)]
                            = maf2_0ElementCode(dataDist(g), magnitudes, signBit);
                }
            }

            EXPECT_EQ(dgen.getScaleBytes(), scales) << "threads=" << threads;
            const auto ref = dgen.getReferenceDouble();
            ASSERT_EQ(ref.size(), data.size());
            for(index_t i = 0; i < static_cast<index_t>(data.size()); ++i)
            {
                const double expected
                    = decode<TypeParam>(scales[dgen.scaleIndexForData(i)], data[i]);
                ASSERT_EQ(ref[i], expected) << "threads=" << threads << " i=" << i;
                ASSERT_EQ(std::signbit(ref[i]), std::signbit(expected)) << "i=" << i;
            }
            if constexpr(TypeParam::dataInfo.exponentBits + TypeParam::dataInfo.mantissaBits == 7)
            {
                EXPECT_EQ(dgen.getDataBytes(), data) << "threads=" << threads;
            }
        }
    }

    // Each scale byte's probability: for E8M0, 1/128 for each of 2^-127 .. 2^0; otherwise the
    // length of its rounding interval within [0, 1] (intervals end at the midpoints between
    // neighbouring scale values; ties have probability zero).
    TYPED_TEST(Maf2_1Test, ScaleBytesFollowUniform)
    {
        const index_t            blocks = 1 << 17;
        DataGenerator<TypeParam> dgen;
        dgen.generate({blocks}, {1}, maf2_1Options(1));
        const auto scales = dgen.getScaleBytes();
        const auto table  = sortedFiniteScales<TypeParam>();

        std::map<uint8_t, double> expected;
        if constexpr(scale_info_t<TypeParam>::mantissaBits == 0)
        {
            for(auto b : maf2_1PowerOfTwoScaleBytes(0.0, 1.0, table))
                expected[b] += double(blocks) / 128;
        }
        else
        {
            for(size_t k = 0; k < table.size(); ++k)
            {
                const double lo = k == 0 ? 0.0 : 0.5 * (table[k - 1].first + table[k].first);
                const double hi = k + 1 == table.size()
                                      ? INFINITY
                                      : 0.5 * (table[k].first + table[k + 1].first);
                const double p  = overlap(lo, hi, 0.0, 1.0);
                if(p > 0)
                    expected[table[k].second] += p * blocks;
            }
        }

        std::map<uint8_t, double> observed;
        for(auto s : scales)
        {
            ASSERT_TRUE(expected.count(s)) << "unexpected scale byte " << int(s);
            observed[s] += 1;
        }
        // At most 128 pooled bins; the 1e-6 upper quantile for 127 degrees of freedom is < 230.
        EXPECT_LT(pooledChi2(expected, observed), 230.0);
    }

    // Each element value's probability is the length of its rounding interval within [-1, 1],
    // over 2. Codes that decode to the same value share a bin (the FP4 and FP6 decoders return
    // +0 for -0; FP8 keeps -0 apart). The unscaled value is the reference divided by its block
    // scale, which is exact (a few significant bits each); zero-scale blocks are skipped.
    TYPED_TEST(Maf2_1Test, DataValuesFollowRoundedUniform)
    {
        const index_t            elements = 1 << 18;
        DataGenerator<TypeParam> dgen;
        dgen.generate({elements}, {1}, maf2_1Options(32));
        const auto refScaled = dgen.getReferenceDouble();
        const auto scaleB    = dgen.getScaleBytes();

        const uint8_t one        = scaleOneByte<TypeParam>();
        uint8_t       oneCode[1] = {0}, oneScale[1] = {0};
        setOne<TypeParam>(oneScale, oneCode, 0, 0, false);
        std::vector<double> ref;
        for(index_t i = 0; i < elements; ++i)
        {
            const double scale = decode<TypeParam>(scaleB[dgen.scaleIndexForData(i)], oneCode[0]);
            if(scale != 0)
                ref.push_back(refScaled[i] / scale);
        }
        const double n = static_cast<double>(ref.size());
        ASSERT_GT(n, 0.99 * elements);

        const uint8_t signBit    = signBitOf<TypeParam>();
        const auto    magnitudes = sortedNonNegativeCodes<TypeParam>(one, signBit);
        using Key                = std::pair<double, bool>; // value, sign bit
        std::map<Key, double> expected;
        for(size_t k = 0; k < magnitudes.size(); ++k)
        {
            const double m  = magnitudes[k].first;
            const double lo = k == 0 ? 0.0 : 0.5 * (magnitudes[k - 1].first + m);
            const double hi
                = k + 1 == magnitudes.size() ? INFINITY : 0.5 * (m + magnitudes[k + 1].first);
            const double p = overlap(lo, hi, 0.0, 1.0) / 2 * n;
            if(p == 0)
                continue;
            const double pos = decode<TypeParam>(one, magnitudes[k].second);
            const double neg
                = decode<TypeParam>(one, static_cast<uint8_t>(magnitudes[k].second | signBit));
            expected[{pos, static_cast<bool>(std::signbit(pos))}] += p;
            expected[{neg, static_cast<bool>(std::signbit(neg))}] += p;
        }

        std::map<Key, double> observed;
        for(double v : ref)
        {
            const Key key{v, static_cast<bool>(std::signbit(v))};
            ASSERT_TRUE(expected.count(key)) << "unexpected value " << v;
            observed[key] += 1;
        }
        // At most ~130 pooled bins (E5M2); the 1e-6 upper quantile for 130 dof is < 235.
        EXPECT_LT(pooledChi2(expected, observed), 235.0) << "bins=" << expected.size();
        for(double v : ref)
            ASSERT_LE(std::abs(v), 1.0);
    }

    TYPED_TEST(Maf2_1Test, ReferenceFloatMatchesBytes)
    {
        DataGenerator<TypeParam> dgen;
        dgen.generate({128, 16}, {1, 128}, maf2_1Options(32));
        const auto refD = dgen.getReferenceDouble();
        const auto refF = dgen.getReferenceFloat();
        ASSERT_EQ(refD.size(), refF.size());
        for(size_t i = 0; i < refD.size(); ++i)
            EXPECT_EQ(refF[i], static_cast<float>(refD[i])) << "i=" << i;
    }

    TYPED_TEST(Maf2_1Test, IgnoresRangeAndSpecialValueOptions)
    {
        auto run = [](DataGeneratorOptions opts) {
            DataGenerator<TypeParam> dgen;
            dgen.generate({64, 8}, {1, 64}, opts);
            return std::make_pair(dgen.getDataBytes(), dgen.getScaleBytes());
        };
        const auto base    = run(maf2_1Options(32));
        auto       opts    = maf2_1Options(32);
        opts.min           = -0.5;
        opts.max           = 0.5;
        opts.includeNaN    = true;
        opts.includeInf    = true;
        opts.forceDenorm   = true;
        opts.clampToF32    = true;
        opts.scaleInitMode = Ones{};
        EXPECT_EQ(run(opts), base);
    }
} // namespace
