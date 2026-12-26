// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// core/float_text.h: the same text for a double on every platform.
// - Everywhere: recorded texts (glibc's, which Lua 5.4.7 prints; tests/jkl/cases/semantics.cases has the
//   same values through jkl) for non-finite values, exact ties, subnormals, extremes, %a and every flag.
// - With glibc: the formatter against glibc's snprintf over random and edge doubles, every conversion, a set
//   of flags, widths and precisions.

#include "core/float_text.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <tuple>
#include <vector>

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

constexpr double INF = std::numeric_limits<double>::infinity();
const double NAN_POS = std::fabs(std::numeric_limits<double>::quiet_NaN());
const double NAN_NEG = -NAN_POS;

// (form, value, text)
using Recorded = std::tuple<const char*, double, const char*>;

void recorded()
{
    const std::vector<Recorded> cases = {
        // inf and nan: the sign bit, glibc's words, upper case for A E G; '0' pads with spaces.
        {"%f", NAN_NEG, "-nan"},
        {"%f", NAN_POS, "nan"},
        {"%e", INF, "inf"},
        {"%g", -INF, "-inf"},
        {"%a", NAN_NEG, "-nan"},
        {"%E", NAN_POS, "NAN"},
        {"%G", -INF, "-INF"},
        {"%A", INF, "INF"},
        {"%+f", NAN_POS, "+nan"},
        {"% f", NAN_POS, " nan"},
        {"%05f", NAN_POS, "  nan"},
        {"%-6g", INF, "inf   "},
        {"%10.2e", NAN_NEG, "      -nan"},
        // Exact ties round to even.
        {"%.0f", 0.5, "0"},
        {"%.0f", 1.5, "2"},
        {"%.0f", 2.5, "2"},
        {"%.0f", -2.5, "-2"},
        {"%.0f", -0.5, "-0"},
        {"%.2f", 0.125, "0.12"},
        {"%.2f", 0.375, "0.38"},
        {"%.2f", 1.125, "1.12"},
        {"%.3f", 1.0625, "1.062"},
        {"%.0e", 2.5, "2e+00"},
        {"%.1e", 1.25, "1.2e+00"},
        {"%.1g", 2.5, "2"},
        {"%.2g", 12.5, "12"},
        {"%.14g", 0x1p-21, "4.7683715820312e-07"},
        {"%.14g", 123456789012345.0, "1.2345678901234e+14"},
        {"%.14g", 123456789012355.0, "1.2345678901236e+14"},
        // %g's style choice, trailing zeros, '#'.
        {"%g", 1e-5, "1e-05"},
        {"%g", 1e-4, "0.0001"},
        {"%g", 123456, "123456"},
        {"%g", 1234567, "1.23457e+06"},
        {"%g", 100000, "100000"},
        {"%g", 1e15, "1e+15"},
        {"%.0g", 0.5, "0.5"},
        {"%#g", 1.0, "1.00000"},
        {"%#.3g", 1.5, "1.50"},
        {"%#.0g", 0.5, "0.5"},
        {"%#.0f", 2.0, "2."},
        {"%#.0e", 2.0, "2.e+00"},
        // glibc drops the fraction digits when %#g's rounding carries into one more digit.
        {"%#.2g", 99.5, "1.e+02"},
        {"%#g", 999999.5, "1.e+06"},
        {"%#.3g", 999.7, "1.e+03"},
        {"%#.3g", 1000, "1.00e+03"},
        // Zero, subnormals, extremes.
        {"%e", 0.0, "0.000000e+00"},
        {"%+e", -0.0, "-0.000000e+00"},
        {"%.3e", 5e-324, "4.941e-324"},
        {"%g", 1e-310, "1e-310"},
        {"%.17g", 0x1p-1074, "4.9406564584124654e-324"},
        {"%f", 1e-5, "0.000010"},
        {"%e", 1.7976931348623157e308, "1.797693e+308"},
        {"%.14g", 1.7976931348623157e308, "1.7976931348623e+308"},
        {"%.14g", 2.2250738585072014e-308, "2.2250738585072e-308"},
        {"%5.1f", 1e22, "10000000000000000000000.0"},
        {"%.3g", 1e22, "1e+22"},
        {"%g", 0x1p63, "9.22337e+18"},
        {"%.40f", 0.1, "0.1000000000000000055511151231257827021182"},
        // Flags and width.
        {"%10.3f", 3.0625, "     3.062"},
        {"%-10.3f", 3.0625, "3.062     "},
        {"%010.3f", -3.0625, "-00003.062"},
        {"%+.2e", 12345.678, "+1.23e+04"},
        {"% .2e", 12345.678, " 1.23e+04"},
        {"%+010.2f", -1.5, "-000001.50"},
        {"%-+8.1f", 2.25, "+2.2    "},
        // %a: the shortest fraction, glibc's subnormal and zero forms, rounding to a precision.
        {"%a", 5e-324, "0x0.0000000000001p-1022"},
        {"%a", 0x1p-1022, "0x1p-1022"},
        {"%a", -0.0, "-0x0p+0"},
        {"%a", 0.1, "0x1.999999999999ap-4"},
        {"%a", 1.0, "0x1p+0"},
        {"%.0a", 1.5, "0x2p+0"},
        {"%.0a", 2.5, "0x1p+1"},
        {"%.1a", 1.03125, "0x1.0p+0"},
        {"%#a", 1.0, "0x1.p+0"},
        {"%+a", 1.0, "+0x1p+0"},
        {"%A", 255.5, "0X1.FFP+7"},
        {"%.20a", 0.1, "0x1.999999999999a0000000p-4"},
        {"%.3A", 1.99999, "0X2.000P+0"},
        {"%025a", -0.1, "-0x00001.999999999999ap-4"},
        {"% a", 2.0, " 0x1p+1"},
    };
    for(const auto& [form, v, text] : cases)
    {
        const std::string got = jitkc::formatFloat(form, v);
        CHECK(got == text, "%s of %.17g: '%s', want '%s'", form, v, got.c_str(), text);
    }
    CHECK(jitkc::floatG(NAN_NEG, 14) == "-nan", "floatG -nan");
    CHECK(jitkc::floatG(0.1, 6) == "0.1", "floatG 0.1");
    // Malformed forms give nothing (the callers validate first).
    for(const char* bad : {"", "f", "%", "%d", "%5.2", "%lf", "%f ", "%F"})
    {
        CHECK(jitkc::formatFloat(bad, 1.0).empty(), "'%s' accepted", bad);
    }
}

#if defined(__GLIBC__)
void againstGlibc()
{
    std::vector<double> vals = {0.0,   -0.0,    0.5,     1.5,      2.5,    0.125,     1e20,
                                1e-20, 0.1,     100,     5e-324,   1e-310, 1e308,     INF,
                                -INF,  NAN_POS, NAN_NEG, 999999.5, 99.5,   9.9999995, 0.000099995};
    std::mt19937_64 rng(20261203);
    for(int i = 0; i < 1500; ++i)
    {
        const uint64_t bits = rng();
        double d = 0;
        std::memcpy(&d, &bits, sizeof d);
        vals.push_back(d);
        // Exact decimal ties, and values that are short in binary.
        vals.push_back(
            std::ldexp(static_cast<double>(rng() % 4096) + 0.5, -static_cast<int>(rng() % 12)));
        vals.push_back(static_cast<double>(static_cast<int64_t>(rng() % 2000001) - 1000000) / 8.0);
    }
    const auto flags = {"", "-", "+", " ", "#", "0", "+0", " #0"};
    const auto widths = {"", "12", "30"};
    const auto precs = {"", ".0", ".1", ".2", ".5", ".13", ".14", ".17", ".40"};
    long n = 0;
    std::vector<char> ref(1024);
    for(const char* fl : flags)
    {
        for(const char* w : widths)
        {
            for(const char* p : precs)
            {
                for(const char c : std::string("aAeEfgG"))
                {
                    const std::string form = std::string("%") + fl + w + p + c;
                    for(const double v : vals)
                    {
                        std::snprintf(ref.data(), ref.size(), form.c_str(), v);
                        const std::string got = jitkc::formatFloat(form, v);
                        CHECK(got == ref.data(),
                              "%s of %.17g: '%s', glibc '%s'",
                              form.c_str(),
                              v,
                              got.c_str(),
                              ref.data());
                        ++n;
                    }
                }
            }
        }
    }
    std::printf("  %ld conversions equal to glibc's\n", n);
}
#endif

} // namespace

int main()
{
    recorded();
#if defined(__GLIBC__)
    againstGlibc();
#else
    std::printf("  no glibc: recorded texts only\n");
#endif
    std::printf("%s (%d failures)\n", gFailures == 0 ? "PASS" : "FAIL", gFailures);
    return gFailures == 0 ? 0 : 1;
}
