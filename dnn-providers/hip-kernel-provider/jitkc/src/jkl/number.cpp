// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "jkl/number.h"

#include "core/float_text.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace jitkc::jkl
{

namespace
{

bool isSpace(char c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r';
}

int hexDigit(char c)
{
    if(c >= '0' && c <= '9')
    {
        return c - '0';
    }
    if(c >= 'a' && c <= 'f')
    {
        return c - 'a' + 10;
    }
    if(c >= 'A' && c <= 'F')
    {
        return c - 'A' + 10;
    }
    return -1;
}

bool textToInt(std::string_view s, int64_t& out)
{
    size_t i = 0;
    const size_t n = s.size();
    while(i < n && isSpace(s[i]))
    {
        ++i;
    }
    bool neg = false;
    if(i < n && (s[i] == '-' || s[i] == '+'))
    {
        neg = s[i] == '-';
        ++i;
    }
    uint64_t a = 0;
    bool any = false;
    if(i + 1 < n && s[i] == '0' && (s[i + 1] == 'x' || s[i + 1] == 'X'))
    {
        i += 2;
        for(int d = 0; i < n && (d = hexDigit(s[i])) >= 0; ++i)
        {
            a = a * 16 + static_cast<uint64_t>(d); // wraps around
            any = true;
        }
    }
    else
    {
        constexpr uint64_t MAX_BY_10
            = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / 10;
        constexpr uint64_t MAX_LAST
            = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) % 10;
        for(; i < n && s[i] >= '0' && s[i] <= '9'; ++i)
        {
            const auto d = static_cast<uint64_t>(s[i] - '0');
            if(a >= MAX_BY_10 && (a > MAX_BY_10 || d > MAX_LAST + (neg ? 1 : 0)))
            {
                return false; // overflow: not an integer numeral (it may still be a float one)
            }
            a = a * 10 + d;
            any = true;
        }
    }
    while(i < n && isSpace(s[i]))
    {
        ++i;
    }
    if(!any || i != n)
    {
        return false;
    }
    out = static_cast<int64_t>(neg ? 0 - a : a);
    return true;
}

bool textToFloat(std::string_view s, double& out)
{
    if(s.find_first_of("nN") != std::string_view::npos)
    {
        return false; // "inf" and "nan" are not numerals
    }
    const std::string z(s);
    char* end = nullptr;
    out = std::strtod(z.c_str(), &end);
    if(end == z.c_str())
    {
        return false;
    }
    while(isSpace(*end))
    {
        ++end;
    }
    return end == z.c_str() + z.size();
}

} // namespace

bool textToNumber(std::string_view s, Value& out)
{
    if(s.find('\0') != std::string_view::npos)
    {
        return false;
    }
    int64_t i = 0;
    if(textToInt(s, i))
    {
        out = Value::integer(i);
        return true;
    }
    double d = 0;
    if(textToFloat(s, d))
    {
        out = Value::number(d);
        return true;
    }
    return false;
}

bool floatToInt(double d, int64_t& out, F2I mode)
{
    double f = std::floor(d);
    if(d != f)
    {
        if(mode == F2I::EXACT)
        {
            return false;
        }
        if(mode == F2I::CEIL)
        {
            f += 1;
        }
    }
    constexpr double LIMIT = 9223372036854775808.0; // 2^63
    if(f >= -LIMIT && f < LIMIT)
    {
        out = static_cast<int64_t>(f);
        return true;
    }
    return false;
}

bool valueToInt(const Value& v, int64_t& out, F2I mode)
{
    if(v.isInt())
    {
        out = v.i();
        return true;
    }
    if(v.isFloat())
    {
        return floatToInt(v.n(), out, mode);
    }
    Value n;
    if(v.isStr() && textToNumber(v.str()->view(), n))
    {
        return valueToInt(n, out, mode);
    }
    return false;
}

bool valueToNumber(const Value& v, Value& out)
{
    if(v.isNumber())
    {
        out = v;
        return true;
    }
    return v.isStr() && textToNumber(v.str()->view(), out);
}

std::string floatText(double d)
{
    // Lua's "%.14g", formatted the same on every platform (core/float_text.h), never by the C library.
    std::string s = jitkc::floatG(d, 14);
    if(s.find_first_not_of("-0123456789") == std::string::npos)
    {
        s += ".0"; // reads as an integer: mark it as a float
    }
    return s;
}

std::string numberText(const Value& v)
{
    if(v.isInt())
    {
        return std::to_string(v.i());
    }
    return floatText(v.n());
}

int64_t intFloorDiv(int64_t a, int64_t b)
{
    if(b == -1)
    {
        return static_cast<int64_t>(0
                                    - static_cast<uint64_t>(a)); // avoids the overflow of MIN / -1
    }
    int64_t q = a / b;
    if((a % b != 0) && ((a ^ b) < 0))
    {
        q -= 1;
    }
    return q;
}

int64_t intMod(int64_t a, int64_t b)
{
    if(b == -1)
    {
        return 0;
    }
    int64_t r = a % b;
    if(r != 0 && (r ^ b) < 0)
    {
        r += b;
    }
    return r;
}

double floatMod(double a, double b)
{
    double m = std::fmod(a, b);
    if((m > 0) ? b < 0 : (m < 0 && b != m))
    {
        m += b;
    }
    return m;
}

int64_t shiftLeft(int64_t x, int64_t y)
{
    if(y < 0)
    {
        if(y <= -64)
        {
            return 0;
        }
        return static_cast<int64_t>(static_cast<uint64_t>(x) >> static_cast<unsigned>(-y));
    }
    if(y >= 64)
    {
        return 0;
    }
    return static_cast<int64_t>(static_cast<uint64_t>(x) << static_cast<unsigned>(y));
}

} // namespace jitkc::jkl
