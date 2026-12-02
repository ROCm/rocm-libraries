// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jkl string library: byte, char, format, len, lower, rep, reverse, sub, upper; strings index it as methods
// (s:sub(1, 2)), and arithmetic on numeric strings converts them. Not in jkl: the pattern functions (find, match,
// gmatch, gsub: jitkc replaces them with an error), pack, packsize, unpack, dump.
#include "jkl/lua_api.h"

#include "jkl/interp.h"
#include "jkl/number.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

namespace
{

lua_Integer posRelat(lua_Integer pos, size_t len)
{
    if(pos > 0)
    {
        return pos;
    }
    if(pos == 0)
    {
        return 1;
    }
    if(pos < -static_cast<lua_Integer>(len))
    {
        return 1;
    }
    return static_cast<lua_Integer>(len) + pos + 1;
}

lua_Integer endPos(lua_State* l, int arg, lua_Integer def, size_t len)
{
    const lua_Integer pos = luaL_optinteger(l, arg, def);
    if(std::cmp_greater(pos, len))
    {
        return static_cast<lua_Integer>(len);
    }
    if(pos >= 0)
    {
        return pos;
    }
    if(pos < -static_cast<lua_Integer>(len))
    {
        return 0;
    }
    return static_cast<lua_Integer>(len) + pos + 1;
}

int strLen(lua_State* l)
{
    size_t len = 0;
    luaL_checklstring(l, 1, &len);
    lua_pushinteger(l, static_cast<lua_Integer>(len));
    return 1;
}

int strSub(lua_State* l)
{
    size_t len = 0;
    const char* s = luaL_checklstring(l, 1, &len);
    lua_Integer start = posRelat(luaL_checkinteger(l, 2), len);
    const lua_Integer end = endPos(l, 3, -1, len);
    start = std::max<lua_Integer>(start, 1);
    if(start <= end)
    {
        lua_pushlstring(l, s + start - 1, static_cast<size_t>(end - start) + 1);
    }
    else
    {
        lua_pushstring(l, "");
    }
    return 1;
}

int strCase(lua_State* l, bool upper)
{
    size_t len = 0;
    const char* s = luaL_checklstring(l, 1, &len);
    std::string r(s, len);
    for(char& c : r)
    {
        c = static_cast<char>(upper ? std::toupper(static_cast<unsigned char>(c))
                                    : std::tolower(static_cast<unsigned char>(c)));
    }
    lua_pushlstring(l, r.data(), r.size());
    return 1;
}
int strUpper(lua_State* l)
{
    return strCase(l, true);
}
int strLower(lua_State* l)
{
    return strCase(l, false);
}

int strReverse(lua_State* l)
{
    size_t len = 0;
    const char* s = luaL_checklstring(l, 1, &len);
    const std::string fwd(s, len);
    const std::string r(fwd.rbegin(), fwd.rend());
    lua_pushlstring(l, r.data(), r.size());
    return 1;
}

int strRep(lua_State* l)
{
    size_t len = 0;
    size_t lsep = 0;
    const char* s = luaL_checklstring(l, 1, &len);
    const lua_Integer n = luaL_checkinteger(l, 2);
    const char* sep = luaL_optlstring(l, 3, "", &lsep);
    if(n <= 0)
    {
        lua_pushstring(l, "");
        return 1;
    }
    constexpr auto MAX_SIZE = static_cast<size_t>(std::numeric_limits<int>::max());
    if(len + lsep < len || len + lsep > MAX_SIZE / static_cast<size_t>(n))
    {
        return luaL_error(l, "resulting string too large");
    }
    const size_t total = static_cast<size_t>(n) * len + static_cast<size_t>(n - 1) * lsep;
    // the budgeted allocation fails before any of a too-large result is built
    l->allocCheck(total);
    std::string r;
    r.reserve(total);
    for(lua_Integer i = 0; i < n; ++i)
    {
        r.append(s, len);
        if(i + 1 < n)
        {
            r.append(sep, lsep);
        }
    }
    lua_pushlstring(l, r.data(), r.size());
    return 1;
}

int strByte(lua_State* l)
{
    size_t len = 0;
    const char* s = luaL_checklstring(l, 1, &len);
    const lua_Integer pi = luaL_optinteger(l, 2, 1);
    const lua_Integer start = posRelat(pi, len);
    const lua_Integer end = endPos(l, 3, pi, len);
    if(start > end)
    {
        return 0;
    }
    if(end - start >= std::numeric_limits<int>::max())
    {
        return luaL_error(l, "string slice too long");
    }
    const int n = static_cast<int>(end - start) + 1;
    luaL_checkstack(l, n, "string slice too long");
    for(int i = 0; i < n; ++i)
    {
        lua_pushinteger(l, static_cast<unsigned char>(s[start + i - 1]));
    }
    return n;
}

int strChar(lua_State* l)
{
    const int n = lua_gettop(l);
    std::string r;
    for(int i = 1; i <= n; ++i)
    {
        const lua_Integer c = luaL_checkinteger(l, i);
        if(c < 0 || c > 255)
        {
            luaL_argerror(l, i, "value out of range");
        }
        r += static_cast<char>(c);
    }
    lua_pushlstring(l, r.data(), r.size());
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

void checkFormat(lua_State* l, const std::string& form, const char* flags, bool precision)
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
        luaL_error(l, "invalid conversion specification: '%s'", form.c_str());
    }
}

void addQuoted(lua_State* l, std::string& b, int arg)
{
    switch(lua_type(l, arg))
    {
    case LUA_TSTRING:
    {
        size_t len = 0;
        const char* s = lua_tolstring(l, arg, &len);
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
    case LUA_TNUMBER:
    {
        std::array<char, 64> buf{};
        if(lua_isinteger(l, arg) == 0)
        {
            const lua_Number n = lua_tonumber(l, arg);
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
                std::snprintf(buf.data(), buf.size(), "%a", n);
                b += buf.data();
            }
        }
        else
        {
            const lua_Integer n = lua_tointeger(l, arg);
            if(n == std::numeric_limits<lua_Integer>::min())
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
    case LUA_TNIL:
    case LUA_TBOOLEAN:
        luaL_tolstring(l, arg, nullptr);
        b += lua_tostring(l, -1);
        lua_pop(l, 1);
        break;
    default:
        luaL_argerror(l, arg, "value has no literal form");
    }
}

int strFormat(lua_State* l)
{
    const int top = lua_gettop(l);
    int arg = 1;
    size_t sfl = 0;
    const char* p = luaL_checklstring(l, arg, &sfl);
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
            return luaL_argerror(l, arg, "no value");
        }
        size_t len = std::strspn(p, "-+#0 123456789.");
        ++len;
        if(len >= MAX_FORMAT - 10)
        {
            luaL_error(l, "invalid format (too long)");
        }
        std::string form = "%" + std::string(p, len);
        p += len;
        const char conv = form.back();
        switch(conv)
        {
        case 'c':
            checkFormat(l, form, "-", false);
            std::snprintf(
                buf.data(), buf.size(), form.c_str(), static_cast<int>(luaL_checkinteger(l, arg)));
            b += buf.data();
            break;
        case 'd':
        case 'i':
        case 'u':
        case 'o':
        case 'x':
        case 'X':
        {
            const lua_Integer n = luaL_checkinteger(l, arg);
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
        case 'f':
        case 'e':
        case 'E':
        case 'g':
        case 'G':
        {
            const lua_Number n = luaL_checknumber(l, arg);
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
            const void* ptr = lua_topointer(l, arg);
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
                return luaL_error(l, "specifier '%%q' cannot have modifiers");
            }
            addQuoted(l, b, arg);
            break;
        case 's':
        {
            size_t sl = 0;
            const char* s = luaL_tolstring(l, arg, &sl);
            if(form.size() == 2)
            {
                b.append(s, sl);
            }
            else
            {
                if(sl != std::strlen(s))
                {
                    luaL_argerror(l, arg, "string contains zeros");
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
            lua_pop(l, 1);
            break;
        }
        default:
            return luaL_error(l, "invalid conversion '%s' to 'format'", form.c_str());
        }
    }
    lua_pushlstring(l, b.data(), b.size());
    return 1;
}

// ---- arithmetic on strings (the string metatable's metamethods)

bool toNum(lua_State* l, int arg)
{
    if(lua_type(l, arg) == LUA_TNUMBER)
    {
        lua_pushvalue(l, arg);
        return true;
    }
    size_t len = 0;
    const char* s = lua_tolstring(l, arg, &len);
    return s != nullptr && lua_stringtonumber(l, s) == len + 1;
}

void tryMeta(lua_State* l, const char* mtname)
{
    lua_settop(l, 2);
    if(lua_type(l, 2) == LUA_TSTRING || luaL_getmetafield(l, 2, mtname) == LUA_TNIL)
    {
        luaL_error(l,
                   "attempt to %s a '%s' with a '%s'",
                   mtname + 2,
                   luaL_typename(l, -2),
                   luaL_typename(l, -1));
    }
    lua_insert(l, -3);
    lua_call(l, 2, 1);
}

int strArith(lua_State* l, int op, const char* mtname)
{
    if(toNum(l, 1) && toNum(l, 2))
    {
        lua_arith(l, op);
    }
    else
    {
        tryMeta(l, mtname);
    }
    return 1;
}

int arithAdd(lua_State* l)
{
    return strArith(l, LUA_OPADD, "__add");
}
int arithSub(lua_State* l)
{
    return strArith(l, LUA_OPSUB, "__sub");
}
int arithMul(lua_State* l)
{
    return strArith(l, LUA_OPMUL, "__mul");
}
int arithMod(lua_State* l)
{
    return strArith(l, LUA_OPMOD, "__mod");
}
int arithPow(lua_State* l)
{
    return strArith(l, LUA_OPPOW, "__pow");
}
int arithDiv(lua_State* l)
{
    return strArith(l, LUA_OPDIV, "__div");
}
int arithIdiv(lua_State* l)
{
    return strArith(l, LUA_OPIDIV, "__idiv");
}
int arithUnm(lua_State* l)
{
    return strArith(l, LUA_OPUNM, "__unm");
}

} // namespace

// NOLINTBEGIN(readability-identifier-naming)
int luaopen_string(lua_State* l)
{
    static const auto FUNCS = std::to_array<luaL_Reg>({{.name = "byte", .func = strByte},
                                                       {.name = "char", .func = strChar},
                                                       {.name = "format", .func = strFormat},
                                                       {.name = "len", .func = strLen},
                                                       {.name = "lower", .func = strLower},
                                                       {.name = "rep", .func = strRep},
                                                       {.name = "reverse", .func = strReverse},
                                                       {.name = "sub", .func = strSub},
                                                       {.name = "upper", .func = strUpper},
                                                       {.name = nullptr, .func = nullptr}});
    static const auto META = std::to_array<luaL_Reg>({{.name = "__add", .func = arithAdd},
                                                      {.name = "__sub", .func = arithSub},
                                                      {.name = "__mul", .func = arithMul},
                                                      {.name = "__mod", .func = arithMod},
                                                      {.name = "__pow", .func = arithPow},
                                                      {.name = "__div", .func = arithDiv},
                                                      {.name = "__idiv", .func = arithIdiv},
                                                      {.name = "__unm", .func = arithUnm},
                                                      {.name = nullptr, .func = nullptr}});
    lua_createtable(l, 0, 9);
    luaL_setfuncs(l, FUNCS.data(), 0);
    lua_createtable(l, 0, 9);
    luaL_setfuncs(l, META.data(), 0);
    lua_pushvalue(l, -2);
    lua_setfield(l, -2, "__index");
    lua_pushstring(l, "");
    lua_pushvalue(l, -2);
    lua_setmetatable(l, -2); // the metatable of every string
    lua_pop(l, 2);
    return 1;
}
// NOLINTEND(readability-identifier-naming)
