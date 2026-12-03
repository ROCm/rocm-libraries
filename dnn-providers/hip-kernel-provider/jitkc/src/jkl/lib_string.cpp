// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jkl string library: byte, char, format, len, lower, rep, reverse, sub, upper; strings index it as methods
// (s:sub(1, 2)), and arithmetic on numeric strings converts them. Not in jkl: the pattern functions (find, match,
// gmatch, gsub: jitkc replaces them with an error), pack, packsize, unpack, dump.
#include "jkl/api.h"

#include "jkl/interp.h"
#include "jkl/number.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

namespace
{

jkl_Integer posRelat(jkl_Integer pos, size_t len)
{
    if(pos > 0)
    {
        return pos;
    }
    if(pos == 0)
    {
        return 1;
    }
    if(pos < -static_cast<jkl_Integer>(len))
    {
        return 1;
    }
    return static_cast<jkl_Integer>(len) + pos + 1;
}

jkl_Integer endPos(jkl_State* l, int arg, jkl_Integer def, size_t len)
{
    const jkl_Integer pos = jklL_optinteger(l, arg, def);
    if(std::cmp_greater(pos, len))
    {
        return static_cast<jkl_Integer>(len);
    }
    if(pos >= 0)
    {
        return pos;
    }
    if(pos < -static_cast<jkl_Integer>(len))
    {
        return 0;
    }
    return static_cast<jkl_Integer>(len) + pos + 1;
}

int strLen(jkl_State* l)
{
    size_t len = 0;
    jklL_checklstring(l, 1, &len);
    jkl_pushinteger(l, static_cast<jkl_Integer>(len));
    return 1;
}

int strSub(jkl_State* l)
{
    size_t len = 0;
    const char* s = jklL_checklstring(l, 1, &len);
    jkl_Integer start = posRelat(jklL_checkinteger(l, 2), len);
    const jkl_Integer end = endPos(l, 3, -1, len);
    start = std::max<jkl_Integer>(start, 1);
    if(start <= end)
    {
        jkl_pushlstring(l, s + start - 1, static_cast<size_t>(end - start) + 1);
    }
    else
    {
        jkl_pushstring(l, "");
    }
    return 1;
}

int strCase(jkl_State* l, bool upper)
{
    size_t len = 0;
    const char* s = jklL_checklstring(l, 1, &len);
    std::string r(s, len);
    for(char& c : r)
    {
        c = static_cast<char>(upper ? std::toupper(static_cast<unsigned char>(c))
                                    : std::tolower(static_cast<unsigned char>(c)));
    }
    jkl_pushlstring(l, r.data(), r.size());
    return 1;
}
int strUpper(jkl_State* l)
{
    return strCase(l, true);
}
int strLower(jkl_State* l)
{
    return strCase(l, false);
}

int strReverse(jkl_State* l)
{
    size_t len = 0;
    const char* s = jklL_checklstring(l, 1, &len);
    const std::string fwd(s, len);
    const std::string r(fwd.rbegin(), fwd.rend());
    jkl_pushlstring(l, r.data(), r.size());
    return 1;
}

int strRep(jkl_State* l)
{
    size_t len = 0;
    size_t lsep = 0;
    const char* s = jklL_checklstring(l, 1, &len);
    const jkl_Integer n = jklL_checkinteger(l, 2);
    const char* sep = jklL_optlstring(l, 3, "", &lsep);
    if(n <= 0)
    {
        jkl_pushstring(l, "");
        return 1;
    }
    constexpr auto MAX_SIZE = static_cast<size_t>(std::numeric_limits<int>::max());
    if(len + lsep < len || len + lsep > MAX_SIZE / static_cast<size_t>(n))
    {
        return jklL_error(l, "resulting string too large");
    }
    const size_t total = static_cast<size_t>(n) * len + static_cast<size_t>(n - 1) * lsep;
    // the budgeted allocation fails before any of a too-large result is built
    l->allocCheck(total);
    std::string r;
    r.reserve(total);
    for(jkl_Integer i = 0; i < n; ++i)
    {
        r.append(s, len);
        if(i + 1 < n)
        {
            r.append(sep, lsep);
        }
    }
    jkl_pushlstring(l, r.data(), r.size());
    return 1;
}

int strByte(jkl_State* l)
{
    size_t len = 0;
    const char* s = jklL_checklstring(l, 1, &len);
    const jkl_Integer pi = jklL_optinteger(l, 2, 1);
    const jkl_Integer start = posRelat(pi, len);
    const jkl_Integer end = endPos(l, 3, pi, len);
    if(start > end)
    {
        return 0;
    }
    if(end - start >= std::numeric_limits<int>::max())
    {
        return jklL_error(l, "string slice too long");
    }
    const int n = static_cast<int>(end - start) + 1;
    jklL_checkstack(l, n, "string slice too long");
    for(int i = 0; i < n; ++i)
    {
        jkl_pushinteger(l, static_cast<unsigned char>(s[start + i - 1]));
    }
    return n;
}

int strChar(jkl_State* l)
{
    const int n = jkl_gettop(l);
    std::string r;
    for(int i = 1; i <= n; ++i)
    {
        const jkl_Integer c = jklL_checkinteger(l, i);
        if(c < 0 || c > 255)
        {
            jklL_argerror(l, i, "value out of range");
        }
        r += static_cast<char>(c);
    }
    jkl_pushlstring(l, r.data(), r.size());
    return 1;
}

// ---- format

constexpr size_t MAX_FORMAT = 32;

const char* get2digits(const char* s)
{
    if(std::isdigit(static_cast<unsigned char>(*s)) != 0)
    {
        ++s;
        if(std::isdigit(static_cast<unsigned char>(*s)) != 0)
        {
            ++s;
        }
    }
    return s;
}

// A validated %a / %A conversion (flags "-+#0 ", width, .precision) as glibc prints it, which Lua's recorded
// semantics follow: the shortest fraction unless a precision is given ("0x1p-1"). The C library's %a differs by
// platform (the MSVC runtime always prints 13 fraction digits: "0x1.0000000000000p-1"), and the same kernel must
// give the same text everywhere.
std::string formatHexFloat(const std::string& form, double v)
{
    const char* p = form.c_str() + 1;
    bool left = false;
    bool plus = false;
    bool space = false;
    bool alt = false;
    bool zero = false;
    for(; std::strchr("-+ #0", *p) != nullptr && *p != '\0'; ++p)
    {
        left = left || *p == '-';
        plus = plus || *p == '+';
        space = space || *p == ' ';
        alt = alt || *p == '#';
        zero = zero || *p == '0';
    }
    int width = 0;
    for(; std::isdigit(static_cast<unsigned char>(*p)) != 0; ++p)
    {
        width = width * 10 + (*p - '0');
    }
    int prec = -1;
    if(*p == '.')
    {
        prec = 0;
        for(++p; std::isdigit(static_cast<unsigned char>(*p)) != 0; ++p)
        {
            prec = prec * 10 + (*p - '0');
        }
    }
    const bool upper = *p == 'A';
    const char* const hex = upper ? "0123456789ABCDEF" : "0123456789abcdef";

    std::string sign;
    if(std::signbit(v))
    {
        sign = "-";
    }
    else if(plus)
    {
        sign = "+";
    }
    else if(space)
    {
        sign = " ";
    }
    std::string body;
    if(std::isinf(v) || std::isnan(v))
    {
        if(std::isinf(v))
        {
            body = upper ? "INF" : "inf";
        }
        else
        {
            body = upper ? "NAN" : "nan";
        }
        zero = false;
    }
    else
    {
        const auto bits = std::bit_cast<uint64_t>(std::fabs(v));
        const int biased = static_cast<int>((bits >> 52) & 0x7ff);
        uint64_t frac = bits & ((uint64_t{1} << 52) - 1);
        uint64_t lead = biased == 0 ? 0 : 1;
        int exp = biased - 1023;
        if(biased == 0)
        {
            exp = frac == 0 ? 0 : -1022;
        }
        int digits = 13;
        if(prec >= 0 && prec < 13)
        {
            // Round to `prec` hex digits, to nearest, ties to even; a carry can make the leading digit 2.
            const int drop = (13 - prec) * 4;
            uint64_t full = (lead << 52) | frac;
            const uint64_t rem = full & ((uint64_t{1} << drop) - 1);
            const uint64_t half = uint64_t{1} << (drop - 1);
            full >>= drop;
            if(rem > half || (rem == half && (full & 1) != 0))
            {
                ++full;
            }
            lead = full >> (prec * 4);
            frac = full & ((uint64_t{1} << (prec * 4)) - 1);
            digits = prec;
        }
        std::string fd;
        for(int i = digits - 1; i >= 0; --i)
        {
            fd += hex[(frac >> (i * 4)) & 0xf];
        }
        if(prec < 0)
        {
            fd.erase(fd.find_last_not_of('0') + 1);
        }
        else if(prec > 13)
        {
            fd.append(static_cast<size_t>(prec - 13), '0');
        }
        body = std::string(upper ? "0X" : "0x") + hex[lead];
        if(!fd.empty() || alt)
        {
            body += "." + fd;
        }
        body += std::string(upper ? "P" : "p") + (exp < 0 ? "-" : "+")
                + std::to_string(std::abs(exp));
    }
    const int len = static_cast<int>(sign.size() + body.size());
    if(width <= len)
    {
        return sign + body;
    }
    const auto pad = static_cast<size_t>(width - len);
    if(left)
    {
        return sign + body + std::string(pad, ' ');
    }
    if(zero)
    {
        return sign + body.substr(0, 2) + std::string(pad, '0') + body.substr(2);
    }
    return std::string(pad, ' ') + sign + body;
}

void checkFormat(jkl_State* l, const std::string& form, const char* flags, bool precision)
{
    const char* spec = form.c_str() + 1;
    spec += std::strspn(spec, flags);
    if(*spec != '0')
    {
        spec = get2digits(spec);
        if(*spec == '.' && precision)
        {
            ++spec;
            spec = get2digits(spec);
        }
    }
    if(std::isalpha(static_cast<unsigned char>(*spec)) == 0)
    {
        jklL_error(l, "invalid conversion specification: '%s'", form.c_str());
    }
}

void addQuoted(jkl_State* l, std::string& b, int arg)
{
    switch(jkl_type(l, arg))
    {
    case JKL_TSTRING:
    {
        size_t len = 0;
        const char* s = jkl_tolstring(l, arg, &len);
        b += '"';
        for(size_t i = 0; i < len; ++i)
        {
            const auto c = static_cast<unsigned char>(s[i]);
            if(c == '"' || c == '\\' || c == '\n')
            {
                b += '\\';
                b += static_cast<char>(c);
            }
            else if(std::iscntrl(c) != 0)
            {
                std::array<char, 10> buf{};
                const bool digitNext
                    = i + 1 < len && std::isdigit(static_cast<unsigned char>(s[i + 1])) != 0;
                std::snprintf(
                    buf.data(), buf.size(), digitNext ? "\\%03d" : "\\%d", static_cast<int>(c));
                b += buf.data();
            }
            else
            {
                b += static_cast<char>(c);
            }
        }
        b += '"';
        break;
    }
    case JKL_TNUMBER:
    {
        if(jkl_isinteger(l, arg) == 0)
        {
            const jkl_Number n = jkl_tonumber(l, arg);
            if(n == HUGE_VAL)
            {
                b += "1e9999";
            }
            else if(n == -HUGE_VAL)
            {
                b += "-1e9999";
            }
            else if(n != n)
            {
                b += "(0/0)";
            }
            else
            {
                b += formatHexFloat("%a", n);
            }
        }
        else
        {
            const jkl_Integer n = jkl_tointeger(l, arg);
            if(n == std::numeric_limits<jkl_Integer>::min())
            {
                b += "0x8000000000000000";
            }
            else
            {
                b += std::to_string(n);
            }
        }
        break;
    }
    case JKL_TNIL:
    case JKL_TBOOLEAN:
        jklL_tolstring(l, arg, nullptr);
        b += jkl_tostring(l, -1);
        jkl_pop(l, 1);
        break;
    default:
        jklL_argerror(l, arg, "value has no literal form");
    }
}

int strFormat(jkl_State* l)
{
    const int top = jkl_gettop(l);
    int arg = 1;
    size_t sfl = 0;
    const char* p = jklL_checklstring(l, arg, &sfl);
    const char* end = p + sfl;
    std::string b;
    std::array<char, 512> buf{};
    while(p < end)
    {
        if(*p != '%')
        {
            b += *p++;
            continue;
        }
        if(*++p == '%')
        {
            b += *p++;
            continue;
        }
        if(++arg > top)
        {
            return jklL_argerror(l, arg, "no value");
        }
        size_t len = std::strspn(p, "-+#0 123456789.");
        ++len;
        if(len >= MAX_FORMAT - 10)
        {
            jklL_error(l, "invalid format (too long)");
        }
        std::string form = "%" + std::string(p, len);
        p += len;
        const char conv = form.back();
        switch(conv)
        {
        case 'c':
            checkFormat(l, form, "-", false);
            std::snprintf(
                buf.data(), buf.size(), form.c_str(), static_cast<int>(jklL_checkinteger(l, arg)));
            b += buf.data();
            break;
        case 'd':
        case 'i':
        case 'u':
        case 'o':
        case 'x':
        case 'X':
        {
            const jkl_Integer n = jklL_checkinteger(l, arg);
            const char* flags = "-#0"; // o, x, X
            if(conv == 'd' || conv == 'i')
            {
                flags = "-+0 ";
            }
            else if(conv == 'u')
            {
                flags = "-0";
            }
            checkFormat(l, form, flags, true);
            form.insert(form.size() - 1, "ll");
            std::snprintf(buf.data(), buf.size(), form.c_str(), static_cast<long long>(n));
            b += buf.data();
            break;
        }
        case 'a':
        case 'A':
        {
            const jkl_Number n = jklL_checknumber(l, arg);
            checkFormat(l, form, "-+#0 ", true);
            b += formatHexFloat(form, n);
            break;
        }
        case 'f':
        case 'e':
        case 'E':
        case 'g':
        case 'G':
        {
            const jkl_Number n = jklL_checknumber(l, arg);
            checkFormat(l, form, "-+#0 ", true);
            const int need = std::snprintf(nullptr, 0, form.c_str(), n);
            std::string out(static_cast<size_t>(need) + 1, '\0');
            std::snprintf(out.data(), out.size(), form.c_str(), n);
            out.resize(static_cast<size_t>(need));
            b += out;
            break;
        }
        case 'p':
        {
            const void* ptr = jkl_topointer(l, arg);
            checkFormat(l, form, "-", false);
            if(ptr == nullptr)
            {
                form.back() = 's';
                std::snprintf(buf.data(), buf.size(), form.c_str(), "(null)");
            }
            else
            {
                std::snprintf(buf.data(), buf.size(), form.c_str(), ptr);
            }
            b += buf.data();
            break;
        }
        case 'q':
            if(form.size() > 2)
            {
                return jklL_error(l, "specifier '%%q' cannot have modifiers");
            }
            addQuoted(l, b, arg);
            break;
        case 's':
        {
            size_t sl = 0;
            const char* s = jklL_tolstring(l, arg, &sl);
            if(form.size() == 2)
            {
                b.append(s, sl);
            }
            else
            {
                if(sl != std::strlen(s))
                {
                    jklL_argerror(l, arg, "string contains zeros");
                }
                checkFormat(l, form, "-", true);
                if(form.find('.') == std::string::npos && sl >= 100)
                {
                    b.append(s, sl);
                }
                else
                {
                    std::snprintf(buf.data(), buf.size(), form.c_str(), s);
                    b += buf.data();
                }
            }
            jkl_pop(l, 1);
            break;
        }
        default:
            return jklL_error(l, "invalid conversion '%s' to 'format'", form.c_str());
        }
    }
    jkl_pushlstring(l, b.data(), b.size());
    return 1;
}

// ---- arithmetic on strings (the string metatable's metamethods)

bool toNum(jkl_State* l, int arg)
{
    if(jkl_type(l, arg) == JKL_TNUMBER)
    {
        jkl_pushvalue(l, arg);
        return true;
    }
    size_t len = 0;
    const char* s = jkl_tolstring(l, arg, &len);
    return s != nullptr && jkl_stringtonumber(l, s) == len + 1;
}

void tryMeta(jkl_State* l, const char* mtname)
{
    jkl_settop(l, 2);
    if(jkl_type(l, 2) == JKL_TSTRING || jklL_getmetafield(l, 2, mtname) == JKL_TNIL)
    {
        jklL_error(l,
                   "attempt to %s a '%s' with a '%s'",
                   mtname + 2,
                   jklL_typename(l, -2),
                   jklL_typename(l, -1));
    }
    jkl_insert(l, -3);
    jkl_call(l, 2, 1);
}

int strArith(jkl_State* l, int op, const char* mtname)
{
    if(toNum(l, 1) && toNum(l, 2))
    {
        jkl_arith(l, op);
    }
    else
    {
        tryMeta(l, mtname);
    }
    return 1;
}

int arithAdd(jkl_State* l)
{
    return strArith(l, JKL_OPADD, "__add");
}
int arithSub(jkl_State* l)
{
    return strArith(l, JKL_OPSUB, "__sub");
}
int arithMul(jkl_State* l)
{
    return strArith(l, JKL_OPMUL, "__mul");
}
int arithMod(jkl_State* l)
{
    return strArith(l, JKL_OPMOD, "__mod");
}
int arithPow(jkl_State* l)
{
    return strArith(l, JKL_OPPOW, "__pow");
}
int arithDiv(jkl_State* l)
{
    return strArith(l, JKL_OPDIV, "__div");
}
int arithIdiv(jkl_State* l)
{
    return strArith(l, JKL_OPIDIV, "__idiv");
}
int arithUnm(jkl_State* l)
{
    return strArith(l, JKL_OPUNM, "__unm");
}

} // namespace

// NOLINTBEGIN(readability-identifier-naming)
int jklopen_string(jkl_State* l)
{
    static const auto FUNCS = std::to_array<jklL_Reg>({{.name = "byte", .func = strByte},
                                                       {.name = "char", .func = strChar},
                                                       {.name = "format", .func = strFormat},
                                                       {.name = "len", .func = strLen},
                                                       {.name = "lower", .func = strLower},
                                                       {.name = "rep", .func = strRep},
                                                       {.name = "reverse", .func = strReverse},
                                                       {.name = "sub", .func = strSub},
                                                       {.name = "upper", .func = strUpper},
                                                       {.name = nullptr, .func = nullptr}});
    static const auto META = std::to_array<jklL_Reg>({{.name = "__add", .func = arithAdd},
                                                      {.name = "__sub", .func = arithSub},
                                                      {.name = "__mul", .func = arithMul},
                                                      {.name = "__mod", .func = arithMod},
                                                      {.name = "__pow", .func = arithPow},
                                                      {.name = "__div", .func = arithDiv},
                                                      {.name = "__idiv", .func = arithIdiv},
                                                      {.name = "__unm", .func = arithUnm},
                                                      {.name = nullptr, .func = nullptr}});
    jkl_createtable(l, 0, 9);
    jklL_setfuncs(l, FUNCS.data(), 0);
    jkl_createtable(l, 0, 9);
    jklL_setfuncs(l, META.data(), 0);
    jkl_pushvalue(l, -2);
    jkl_setfield(l, -2, "__index");
    jkl_pushstring(l, "");
    jkl_pushvalue(l, -2);
    jkl_setmetatable(l, -2); // the metatable of every string
    jkl_pop(l, 2);
    return 1;
}
// NOLINTEND(readability-identifier-naming)
