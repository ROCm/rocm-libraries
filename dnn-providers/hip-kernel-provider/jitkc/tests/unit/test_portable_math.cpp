// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// src/core/portable_math.h: the checked int64 arithmetic and the f32 <-> f16 conversions the client
// library uses instead of __builtin_*_overflow, __int128 and _Float16 (MSVC has none of them).
//   jitkc_test_portable_math [--full]     --full: every f32 pattern (2^32) instead of a stride of 251
// Where the compiler has the extensions (GCC, Clang), every result is compared with them; elsewhere
// (MSVC) the tests check the same cases against exact reference values and properties.
#include "core/portable_math.h"

#include <bit>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

// -DJITKC_TEST_NO_EXTENSIONS builds the MSVC configuration (reference values only) with GCC or Clang.
#if !defined(JITKC_TEST_NO_EXTENSIONS)
#if defined(__GNUC__) || defined(__clang__)
#define JITKC_HAVE_BUILTIN_OVERFLOW 1
#endif
#if defined(__SIZEOF_INT128__)
#define JITKC_HAVE_INT128 1
#endif
#if defined(__FLT16_MANT_DIG__)
#define JITKC_HAVE_FLOAT16 1
#endif
#endif

namespace
{

int gFailures = 0;
#define CHECK(cond, ...)                                                      \
    do                                                                        \
    {                                                                         \
        const bool checkPassed = static_cast<bool>(cond);                     \
        if(!checkPassed)                                                      \
        {                                                                     \
            if(++gFailures <= 20)                                             \
            {                                                                 \
                std::printf("  FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
                std::printf(__VA_ARGS__);                                     \
                std::printf("\n");                                            \
            }                                                                 \
        }                                                                     \
    } while(0)

constexpr int64_t I64_MIN = std::numeric_limits<int64_t>::min();
constexpr int64_t I64_MAX = std::numeric_limits<int64_t>::max();

std::vector<int64_t> edgeValues()
{
    std::vector<int64_t> v = {0,
                              1,
                              -1,
                              2,
                              -2,
                              3,
                              -3,
                              7,
                              -7,
                              I64_MAX,
                              I64_MIN,
                              I64_MAX - 1,
                              I64_MIN + 1,
                              I64_MAX / 2,
                              I64_MIN / 2,
                              I64_MAX / 2 + 1,
                              I64_MIN / 2 - 1,
                              int64_t(1) << 31,
                              -(int64_t(1) << 31),
                              int64_t(1) << 32,
                              -(int64_t(1) << 32),
                              (int64_t(1) << 32) - 1,
                              (int64_t(1) << 32) + 1,
                              int64_t(3037000499),
                              int64_t(3037000500),
                              -int64_t(3037000499),
                              -int64_t(3037000500),
                              int64_t(1) << 62,
                              -(int64_t(1) << 62),
                              int64_t(4294967296LL * 3),
                              int64_t(0x7fffffff),
                              int64_t(0x80000000LL)};
    // Plus a deterministic pseudo-random spread over every magnitude.
    uint64_t s = 0x9e3779b97f4a7c15ull;
    for(int i = 0; i < 400; ++i)
    {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        v.push_back(static_cast<int64_t>(s >> (s % 63)));
        v.push_back(-static_cast<int64_t>(s >> (s % 63)));
    }
    return v;
}

// Exact references without the extensions: long double is not wide enough everywhere, so these
// decide overflow with comparisons only.
bool refAddOverflow(int64_t a, int64_t b)
{
    return (b > 0 && a > I64_MAX - b) || (b < 0 && a < I64_MIN - b);
}
bool refSubOverflow(int64_t a, int64_t b)
{
    return (b < 0 && a > I64_MAX + b) || (b > 0 && a < I64_MIN + b);
}
bool refMulOverflow(int64_t a, int64_t b)
{
    if(a == 0 || b == 0)
    {
        return false;
    }
    if(a == -1)
    {
        return b == I64_MIN;
    }
    if(b == -1)
    {
        return a == I64_MIN;
    }
    if(a > 0)
    {
        return b > 0 ? a > I64_MAX / b : b < I64_MIN / a;
    }
    return b > 0 ? a < I64_MIN / b : a < I64_MAX / b; // a < 0
}

void testIntegers()
{
    const std::vector<int64_t> v = edgeValues();
    size_t pairs = 0;
    size_t overflows = 0;
    for(const int64_t a : v)
    {
        for(const int64_t b : v)
        {
            ++pairs;
            int64_t r = 0;
            bool o = jitkc::addOverflow(a, b, &r);
            CHECK(o == refAddOverflow(a, b), "add %" PRId64 " %" PRId64, a, b);
            if(!o)
            {
                CHECK(r == a + b, "add %" PRId64 " %" PRId64 " = %" PRId64, a, b, r);
            }
            overflows += static_cast<size_t>(o);
            o = jitkc::subOverflow(a, b, &r);
            CHECK(o == refSubOverflow(a, b), "sub %" PRId64 " %" PRId64, a, b);
            if(!o)
            {
                CHECK(r == a - b, "sub %" PRId64 " %" PRId64 " = %" PRId64, a, b, r);
            }
            overflows += static_cast<size_t>(o);
            o = jitkc::mulOverflow(a, b, &r);
            CHECK(o == refMulOverflow(a, b), "mul %" PRId64 " %" PRId64, a, b);
            if(!o)
            {
                CHECK(r == a * b, "mul %" PRId64 " %" PRId64 " = %" PRId64, a, b, r);
            }
            overflows += static_cast<size_t>(o);
#if JITKC_HAVE_BUILTIN_OVERFLOW
            int64_t rb = 0;
            int64_t rp = 0;
            CHECK(__builtin_add_overflow(a, b, &rb) == jitkc::addOverflow(a, b, &rp) && rb == rp,
                  "add vs builtin %" PRId64 " %" PRId64,
                  a,
                  b);
            CHECK(__builtin_sub_overflow(a, b, &rb) == jitkc::subOverflow(a, b, &rp) && rb == rp,
                  "sub vs builtin %" PRId64 " %" PRId64,
                  a,
                  b);
            CHECK(__builtin_mul_overflow(a, b, &rb) == jitkc::mulOverflow(a, b, &rp) && rb == rp,
                  "mul vs builtin %" PRId64 " %" PRId64,
                  a,
                  b);
#endif
            if(b > 0)
            {
                const bool c = jitkc::congruent(a, b == 1 ? 0 : a / 3, b);
#if JITKC_HAVE_INT128
                __extension__ typedef __int128 i128;
                const bool ref = ((static_cast<i128>(a) - (b == 1 ? 0 : a / 3)) % b) == 0;
                CHECK(c == ref, "congruent %" PRId64 " %" PRId64, a, b);
#endif
                CHECK(jitkc::congruent(a, a, b), "congruent(a, a, %" PRId64 ")", b);
                (void)c;
            }
        }
    }
    // Spot values whose answers are known by hand.
    int64_t r = 0;
    CHECK(jitkc::mulOverflow(I64_MIN, 1, &r) == false && r == I64_MIN, "I64_MIN * 1");
    CHECK(jitkc::mulOverflow(I64_MIN, -1, &r), "I64_MIN * -1");
    CHECK(jitkc::mulOverflow(int64_t(1) << 62, 2, &r), "2^62 * 2");
    CHECK(!jitkc::mulOverflow(int64_t(1) << 62, -2, &r) && r == I64_MIN, "2^62 * -2");
    CHECK(jitkc::mulOverflow(int64_t(3037000500), int64_t(3037000500), &r), "3037000500^2");
    CHECK(!jitkc::mulOverflow(int64_t(3037000499), int64_t(3037000499), &r)
              && r == int64_t(9223372030926249001LL),
          "3037000499^2");
    CHECK(jitkc::addOverflow(I64_MAX, 1, &r) && jitkc::subOverflow(I64_MIN, 1, &r)
              && !jitkc::subOverflow(-1, I64_MAX, &r) && r == I64_MIN,
          "add/sub edges");
    CHECK(jitkc::congruent(I64_MAX, I64_MIN, 2) == false
              && jitkc::congruent(I64_MAX, I64_MIN + 1, 2) && jitkc::congruent(-1, 1, 2),
          "congruent edges");
    CHECK(jitkc::congruent(I64_MIN, I64_MAX, I64_MAX) == false
              && jitkc::congruent(I64_MIN + 1, 0, I64_MAX) && jitkc::congruent(-5, 7, 4),
          "congruent edges 2");
    uint64_t hi = 0;
    uint64_t lo = 0;
    jitkc::mulU64Wide(~0ull, ~0ull, &hi, &lo);
    CHECK(hi == ~0ull - 1 && lo == 1, "(2^64-1)^2 = %016" PRIx64 "%016" PRIx64, hi, lo);
    std::printf("integers: %zu pairs x {add, sub, mul, congruent}, %zu overflows%s\n",
                pairs,
                overflows,
#if JITKC_HAVE_BUILTIN_OVERFLOW
                ", compared with __builtin_*_overflow"
#else
                ", compared with exact references (no __builtin_*_overflow here)"
#endif
    );
}

uint16_t refHalf(float f)
{
#if JITKC_HAVE_FLOAT16
    const auto h = static_cast<_Float16>(f);
    return std::bit_cast<uint16_t>(h);
#else
    return jitkc::floatToHalfBits(f);
#endif
}

void testHalf([[maybe_unused]] uint64_t stride)
{
    // Every binary16 pattern: exact to f32 and back to the same bits (NaNs: still NaN, quiet).
    size_t nans = 0;
    for(uint32_t h = 0; h < 65536; ++h)
    {
        const auto hb = static_cast<uint16_t>(h);
        const float f = jitkc::halfBitsToFloat(hb);
        const bool isNan = (hb & 0x7c00u) == 0x7c00u && ((hb & 0x3ffu) != 0u);
#if JITKC_HAVE_FLOAT16
        // Signaling NaNs: GCC quiets them, Clang does not; compare with the quiet bit set on both sides.
        CHECK((std::bit_cast<uint32_t>(f) | (isNan ? 0x400000u : 0u))
                  == (std::bit_cast<uint32_t>(static_cast<float>(std::bit_cast<_Float16>(hb)))
                      | (isNan ? 0x400000u : 0u)),
              "half %04x -> f32 %08x, _Float16 gives %08x",
              h,
              std::bit_cast<uint32_t>(f),
              std::bit_cast<uint32_t>(static_cast<float>(std::bit_cast<_Float16>(hb))));
#endif
        if(isNan)
        {
            ++nans;
            CHECK(std::isnan(f) && (std::bit_cast<uint32_t>(f) & 0x400000u),
                  "half %04x -> %a is not a quiet NaN",
                  h,
                  f);
            CHECK(((std::bit_cast<uint32_t>(f) >> 13) & 0x3ffu) == ((hb & 0x3ffu) | 0x200u)
                      && (std::bit_cast<uint32_t>(f) >> 31) == (hb >> 15u),
                  "half NaN %04x: payload or sign lost",
                  h);
            const uint16_t back = jitkc::floatToHalfBits(f);
            CHECK(back == (hb | 0x200u), "half NaN %04x -> f32 -> %04x", h, back);
            CHECK(back == refHalf(f), "half NaN %04x: %04x vs reference %04x", h, back, refHalf(f));
            continue;
        }
        CHECK(jitkc::floatToHalfBits(f) == hb,
              "half %04x -> %a -> %04x",
              h,
              f,
              jitkc::floatToHalfBits(f));
#if JITKC_HAVE_FLOAT16
        CHECK(std::bit_cast<float>(std::bit_cast<uint32_t>(f))
                  == static_cast<float>(std::bit_cast<_Float16>(hb)),
              "half %04x -> f32 differs from _Float16",
              h);
#endif
        // Rounding: the f32 values next to the midpoints with the neighbour above (same sign).
        if((hb & 0x7fffu) < 0x7c00u)
        {
            const float up
                = jitkc::halfBitsToFloat(static_cast<uint16_t>(hb + 1)); // next magnitude (or inf)
            const double mid = (static_cast<double>(f)
                                + static_cast<double>(
                                    (hb & 0x7fffu) == 0x7bffu ? std::copysign(65536.0f, f) : up))
                               / 2;
            const auto m = static_cast<float>(mid); // exact: the midpoint has 12 significant bits
            const float below = std::nextafter(m, f);
            const float above = std::nextafter(m, std::copysign(INFINITY, f));
            const uint16_t expectMid
                = ((hb & 1u) != 0u) ? static_cast<uint16_t>(hb + 1) : hb; // ties to even
            CHECK(jitkc::floatToHalfBits(m) == expectMid,
                  "midpoint above %04x: %04x",
                  h,
                  jitkc::floatToHalfBits(m));
            CHECK(jitkc::floatToHalfBits(below) == hb,
                  "below midpoint above %04x: %04x",
                  h,
                  jitkc::floatToHalfBits(below));
            CHECK(jitkc::floatToHalfBits(above) == static_cast<uint16_t>(hb + 1),
                  "past midpoint above %04x: %04x",
                  h,
                  jitkc::floatToHalfBits(above));
            CHECK(jitkc::floatToHalfBits(m) == refHalf(m)
                      && jitkc::floatToHalfBits(below) == refHalf(below)
                      && jitkc::floatToHalfBits(above) == refHalf(above),
                  "midpoint above %04x differs from the reference",
                  h);
        }
    }
    // Every f32 pattern in a stride (all exponents, signs, NaN payloads, subnormals) against _Float16.
    size_t swept = 0;
#if JITKC_HAVE_FLOAT16
    for(uint64_t x = 0; x <= 0xffffffffull; x += stride)
    {
        const auto f = std::bit_cast<float>(static_cast<uint32_t>(x));
        CHECK(jitkc::floatToHalfBits(f) == refHalf(f),
              "f32 %08" PRIx64 ": %04x vs _Float16 %04x",
              x,
              jitkc::floatToHalfBits(f),
              refHalf(f));
        ++swept;
    }
#endif
    // Known values.
    CHECK(jitkc::floatToHalfBits(1.0f) == 0x3c00 && jitkc::floatToHalfBits(-2.0f) == 0xc000
              && jitkc::floatToHalfBits(65504.0f) == 0x7bff,
          "known");
    CHECK(jitkc::floatToHalfBits(65520.0f) == 0x7c00
              && jitkc::floatToHalfBits(65519.996f) == 0x7bff,
          "overflow boundary");
    CHECK(jitkc::floatToHalfBits(std::ldexp(1.0f, -24)) == 0x0001
              && jitkc::floatToHalfBits(std::ldexp(1.0f, -25)) == 0x0000
              && jitkc::floatToHalfBits(std::nextafter(std::ldexp(1.0f, -25), 1.0f)) == 0x0001
              && jitkc::floatToHalfBits(std::ldexp(3.0f, -25)) == 0x0002
              && jitkc::floatToHalfBits(-0.0f) == 0x8000,
          "subnormal boundaries");
    CHECK(jitkc::floatToHalfBits(INFINITY) == 0x7c00 && jitkc::floatToHalfBits(-INFINITY) == 0xfc00,
          "infinities");
    CHECK(jitkc::floatToHalfBits(std::bit_cast<float>(0x7f800001u)) == 0x7e00
              && jitkc::floatToHalfBits(std::bit_cast<float>(0xffc00000u)) == 0xfe00,
          "NaN quieting");
    std::printf("half: 65536 patterns round-trip (%zu NaNs), every midpoint +-1 ulp, %zu strided "
                "f32 patterns%s\n",
                nans,
                swept,
#if JITKC_HAVE_FLOAT16
                "; compared with _Float16"
#else
                "; no _Float16 here: exact reference values only"
#endif
    );
}

} // namespace

int main(int argc, char** argv)
{
    const bool full = argc > 1 && std::string(argv[1]) == "--full";
    testIntegers();
    testHalf(full ? 1 : 251);
    if(gFailures != 0)
    {
        std::printf("FAIL: %d checks\n", gFailures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
