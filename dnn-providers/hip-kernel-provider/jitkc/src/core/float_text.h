// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

// Text of a double that is the same on every platform: jkl's tostring and string.format (%a %A %e %E %f
// %g %G), BIR text and code-object metadata use it, never the C library's printf or an iostream.
//
// The reference is glibc, which Lua 5.4's recorded semantics follow (kb/language/jkl.md, "Numbers as text"):
// - Finite values: decimal forms come from std::to_chars, which the C++ standard defines as printf in the C
//   locale with exact rounding, and which is pure library code (no locale, no rounding mode, no C runtime).
//   The MSVC runtime's printf differs (%a always prints 13 fraction digits; before Windows 10 2004 its %f
//   rounded exact ties away from zero).
// - inf and nan: "inf", "-inf", "nan" and "-nan" (the sign bit, as glibc prints it; 0/0 on x86 has it set),
//   upper case for %A %E %G. The MSVC runtime prints "-nan(ind)".
// - Flags "-+ #0", a width and a precision, as printf applies them.
//
// Header-only: both the interpreter (jitkc_jkl) and the client library (BIR text) include it.

#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace jitkc
{

// A parsed "%[flags][width][.precision]conversion"; the conversion is one of a A e E f g G.
struct FloatFormat
{
    bool left = false; // '-'
    bool plus = false; // '+'
    bool space = false; // ' '
    bool alt = false; // '#'
    bool zero = false; // '0'
    int width = 0;
    int prec = -1; // none
    char conv = 'g';
};

// Parses form ("%-+ #0", digits, ".digits", one conversion letter; nothing after it). False if malformed.
inline bool parseFloatFormat(std::string_view form, FloatFormat& f)
{
    f = FloatFormat{};
    size_t i = 0;
    if(i >= form.size() || form[i] != '%')
    {
        return false;
    }
    for(++i; i < form.size(); ++i)
    {
        const char c = form[i];
        if(c == '-')
        {
            f.left = true;
        }
        else if(c == '+')
        {
            f.plus = true;
        }
        else if(c == ' ')
        {
            f.space = true;
        }
        else if(c == '#')
        {
            f.alt = true;
        }
        else if(c == '0')
        {
            f.zero = true;
        }
        else
        {
            break;
        }
    }
    const auto digit
        = [&](size_t k) { return k < form.size() && form[k] >= '0' && form[k] <= '9'; };
    for(; digit(i); ++i)
    {
        if(f.width > 9999)
        {
            return false;
        }
        f.width = f.width * 10 + (form[i] - '0');
    }
    if(i < form.size() && form[i] == '.')
    {
        f.prec = 0;
        for(++i; digit(i); ++i)
        {
            if(f.prec > 9999)
            {
                return false;
            }
            f.prec = f.prec * 10 + (form[i] - '0');
        }
    }
    if(i + 1 != form.size())
    {
        return false;
    }
    f.conv = form[i];
    return std::string_view("aAeEfgG").find(f.conv) != std::string_view::npos;
}

namespace float_text_detail
{

inline bool upper(char conv)
{
    return conv == 'A' || conv == 'E' || conv == 'G';
}

// |v| in hex, glibc's form: the shortest fraction unless a precision is given ("0x1p-1"); a precision under
// 13 rounds to nearest, ties to even, and a carry can make the leading digit 2. Subnormals print as
// 0x0.<fraction>p-1022, zero as 0x0p+0.
inline std::string hexBody(const FloatFormat& f, double a)
{
    const char* const hex = upper(f.conv) ? "0123456789ABCDEF" : "0123456789abcdef";
    const auto bits = std::bit_cast<uint64_t>(a);
    const int biased = static_cast<int>((bits >> 52) & 0x7ff);
    uint64_t frac = bits & ((uint64_t{1} << 52) - 1);
    uint64_t lead = biased == 0 ? 0 : 1;
    int exp = biased - 1023;
    if(biased == 0)
    {
        exp = frac == 0 ? 0 : -1022;
    }
    int digits = 13;
    if(f.prec >= 0 && f.prec < 13)
    {
        const int drop = (13 - f.prec) * 4;
        uint64_t full = (lead << 52) | frac;
        const uint64_t rem = full & ((uint64_t{1} << drop) - 1);
        const uint64_t half = uint64_t{1} << (drop - 1);
        full >>= drop;
        if(rem > half || (rem == half && (full & 1) != 0))
        {
            ++full;
        }
        lead = full >> (f.prec * 4);
        frac = full & ((uint64_t{1} << (f.prec * 4)) - 1);
        digits = f.prec;
    }
    std::string fd;
    for(int i = digits - 1; i >= 0; --i)
    {
        fd += hex[(frac >> (i * 4)) & 0xf];
    }
    if(f.prec < 0)
    {
        fd.erase(fd.find_last_not_of('0') + 1);
    }
    else if(f.prec > 13)
    {
        fd.append(static_cast<size_t>(f.prec - 13), '0');
    }
    std::string body = std::string(upper(f.conv) ? "0X" : "0x") + hex[lead];
    if(!fd.empty() || f.alt)
    {
        body += "." + fd;
    }
    body += std::string(upper(f.conv) ? "P" : "p") + (exp < 0 ? "-" : "+")
            + std::to_string(std::abs(exp));
    return body;
}

inline std::string toChars(double a, std::chars_format fmt, int prec)
{
    // The longest: %.<prec>f of DBL_MAX, 309 integer digits.
    std::string out(static_cast<size_t>(prec) + 330, '\0');
    const auto r = std::to_chars(out.data(), out.data() + out.size(), a, fmt, prec);
    out.resize(r.ec == std::errc{} ? static_cast<size_t>(r.ptr - out.data()) : 0);
    return out;
}

// '#': the decimal point stays even with no digit after it (inserted before the exponent, if any).
inline void keepPoint(std::string& s)
{
    if(s.find('.') == std::string::npos)
    {
        const size_t e = s.find('e');
        s.insert(e == std::string::npos ? s.size() : e, ".");
    }
}

// |v| (finite) in decimal: %e %f %g, or upper case.
inline std::string decimalBody(const FloatFormat& f, double a)
{
    const char c = static_cast<char>(f.conv | 0x20);
    std::string s;
    if(c == 'f')
    {
        s = toChars(a, std::chars_format::fixed, f.prec < 0 ? 6 : f.prec);
    }
    else if(c == 'e')
    {
        s = toChars(a, std::chars_format::scientific, f.prec < 0 ? 6 : f.prec);
    }
    else
    {
        int p = f.prec < 0 ? 6 : f.prec;
        p = p == 0 ? 1 : p;
        if(!f.alt)
        {
            s = toChars(a, std::chars_format::general, p);
        }
        else
        {
            // %#g keeps trailing zeros: the style %g picks (by the exponent X of the value rounded to p
            // digits: %f with p-1-X digits if -4 <= X < p, else %e with p-1), without the stripping.
            const std::string e = toChars(a, std::chars_format::scientific, p - 1);
            const size_t at = e.find('e');
            const int x = std::atoi(e.c_str() + at + 1);
            s = (x >= -4 && x < p) ? toChars(a, std::chars_format::fixed, p - 1 - x) : e;
            // glibc, the reference, drops the fraction digits when rounding carries a value with p integer
            // digits into one with p + 1 (%#.2g of 99.5 is "1.e+02", not "1.0e+02"; Lua prints the same).
            if(x == p && a >= 1
               && toChars(std::floor(a), std::chars_format::fixed, 0).size()
                      == static_cast<size_t>(p))
            {
                s = "1." + e.substr(at);
            }
        }
    }
    if(f.alt)
    {
        keepPoint(s);
    }
    if(upper(f.conv))
    {
        for(char& ch : s)
        {
            ch = ch == 'e' ? 'E' : ch;
        }
    }
    return s;
}

} // namespace float_text_detail

inline std::string formatFloat(const FloatFormat& f, double v)
{
    std::string sign;
    if(std::signbit(v))
    {
        sign = "-";
    }
    else if(f.plus)
    {
        sign = "+";
    }
    else if(f.space)
    {
        sign = " ";
    }
    const bool up = float_text_detail::upper(f.conv);
    const bool finite = std::isfinite(v);
    std::string body;
    if(!finite)
    {
        body = std::isinf(v) ? "inf" : "nan";
        if(up)
        {
            body = std::isinf(v) ? "INF" : "NAN";
        }
    }
    else if(f.conv == 'a' || f.conv == 'A')
    {
        body = float_text_detail::hexBody(f, std::fabs(v));
    }
    else
    {
        body = float_text_detail::decimalBody(f, std::fabs(v));
    }
    const size_t len = sign.size() + body.size();
    if(std::cmp_less_equal(f.width, len))
    {
        return sign + body;
    }
    const auto pad = static_cast<size_t>(f.width) - len;
    if(f.left)
    {
        return sign + body + std::string(pad, ' ');
    }
    if(f.zero && finite)
    {
        // After the sign, and after "0x" in hex.
        const size_t at = (f.conv == 'a' || f.conv == 'A') ? 2 : 0;
        return sign + body.substr(0, at) + std::string(pad, '0') + body.substr(at);
    }
    return std::string(pad, ' ') + sign + body;
}

// form: "%[flags][width][.precision]conversion" (a A e E f g G). An empty string if form is malformed.
inline std::string formatFloat(std::string_view form, double v)
{
    FloatFormat f;
    return parseFloatFormat(form, f) ? formatFloat(f, v) : std::string();
}

// "%.<prec>g": Lua's tostring (14), an iostream's default (6).
inline std::string floatG(double v, int prec)
{
    FloatFormat f;
    f.prec = prec;
    return formatFloat(f, v);
}

} // namespace jitkc
