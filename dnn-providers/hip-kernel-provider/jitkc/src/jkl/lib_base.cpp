// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jkl base library: assert, error, getmetatable, ipairs, next, pairs, print, rawequal, rawget, rawlen, rawset,
// select, setmetatable, tonumber, tostring, type, _G. Not in jkl: pcall, xpcall, load, loadfile, dofile, require,
// collectgarbage, warn, _VERSION (kernel code has no protected calls, no code loading and no collector control).
#include "jkl/api.h"

#include <array>

#include <cctype>
#include <cstdio>
#include <cstring>
#include <string>

namespace
{

int baseError(jkl_State* l)
{
    const jkl_Integer level = jklL_optinteger(l, 2, 1);
    jkl_settop(l, 1);
    if(jkl_type(l, 1) == JKL_TSTRING && level > 0)
    {
        jklL_where(l, static_cast<int>(level));
        jkl_pushvalue(l, 1);
        jkl_concat(l, 2);
    }
    return jkl_error(l);
}

int baseAssert(jkl_State* l)
{
    if(jkl_toboolean(l, 1) != 0)
    {
        return jkl_gettop(l);
    }
    jklL_checkany(l, 1);
    jkl_remove(l, 1);
    jkl_pushstring(l, "assertion failed!");
    jkl_settop(l, 1);
    return baseError(l);
}

int baseGetmetatable(jkl_State* l)
{
    jklL_checkany(l, 1);
    if(jkl_getmetatable(l, 1) == 0)
    {
        jkl_pushnil(l);
        return 1;
    }
    jklL_getmetafield(l, 1, "__metatable");
    return 1;
}

int baseSetmetatable(jkl_State* l)
{
    const int t = jkl_type(l, 2);
    jklL_checktype(l, 1, JKL_TTABLE);
    if(t != JKL_TNIL && t != JKL_TTABLE)
    {
        jklL_typeerror(l, 2, "nil or table");
    }
    if(jklL_getmetafield(l, 1, "__metatable") != JKL_TNIL)
    {
        return jklL_error(l, "cannot change a protected metatable");
    }
    jkl_settop(l, 2);
    jkl_setmetatable(l, 1);
    return 1;
}

int baseNext(jkl_State* l)
{
    jklL_checktype(l, 1, JKL_TTABLE);
    jkl_settop(l, 2);
    if(jkl_next(l, 1) != 0)
    {
        return 2;
    }
    jkl_pushnil(l);
    return 1;
}

int basePairs(jkl_State* l)
{
    jklL_checkany(l, 1);
    if(jklL_getmetafield(l, 1, "__pairs") == JKL_TNIL)
    {
        jkl_pushcfunction(l, baseNext);
        jkl_pushvalue(l, 1);
        jkl_pushnil(l);
    }
    else
    {
        jkl_pushvalue(l, 1);
        jkl_call(l, 1, 3);
    }
    return 3;
}

int ipairsAux(jkl_State* l)
{
    const auto i
        = static_cast<jkl_Integer>(static_cast<jkl_Unsigned>(jklL_checkinteger(l, 2)) + 1U);
    jkl_pushinteger(l, i);
    return jkl_geti(l, 1, i) == JKL_TNIL ? 1 : 2;
}

int baseIpairs(jkl_State* l)
{
    jklL_checkany(l, 1);
    jkl_pushcfunction(l, ipairsAux);
    jkl_pushvalue(l, 1);
    jkl_pushinteger(l, 0);
    return 3;
}

int basePrint(jkl_State* l)
{
    const int n = jkl_gettop(l);
    for(int i = 1; i <= n; ++i)
    {
        size_t len = 0;
        const char* s = jklL_tolstring(l, i, &len);
        if(i > 1)
        {
            std::fputc('\t', stdout);
        }
        std::fwrite(s, 1, len, stdout);
        jkl_pop(l, 1);
    }
    std::fputc('\n', stdout);
    std::fflush(stdout);
    return 0;
}

int baseRawequal(jkl_State* l)
{
    jklL_checkany(l, 1);
    jklL_checkany(l, 2);
    jkl_pushboolean(l, jkl_rawequal(l, 1, 2));
    return 1;
}

int baseRawlen(jkl_State* l)
{
    const int t = jkl_type(l, 1);
    if(t != JKL_TTABLE && t != JKL_TSTRING)
    {
        jklL_typeerror(l, 1, "table or string");
    }
    jkl_pushinteger(l, static_cast<jkl_Integer>(jkl_rawlen(l, 1)));
    return 1;
}

int baseRawget(jkl_State* l)
{
    jklL_checktype(l, 1, JKL_TTABLE);
    jklL_checkany(l, 2);
    jkl_settop(l, 2);
    jkl_rawget(l, 1);
    return 1;
}

int baseRawset(jkl_State* l)
{
    jklL_checktype(l, 1, JKL_TTABLE);
    jklL_checkany(l, 2);
    jklL_checkany(l, 3);
    jkl_settop(l, 3);
    jkl_rawset(l, 1);
    return 1;
}

int baseSelect(jkl_State* l)
{
    const int n = jkl_gettop(l);
    if(jkl_type(l, 1) == JKL_TSTRING && *jkl_tostring(l, 1) == '#')
    {
        jkl_pushinteger(l, n - 1);
        return 1;
    }
    jkl_Integer i = jklL_checkinteger(l, 1);
    if(i < 0)
    {
        i = n + i;
    }
    else if(i > n)
    {
        i = n;
    }
    if(i < 1)
    {
        jklL_argerror(l, 1, "index out of range");
    }
    return n - static_cast<int>(i);
}

// A numeral in `base` (2..36): optional spaces and '-', digits, optional spaces; the end of the numeral or null.
const char* strToIntBase(const char* s, int base, jkl_Integer& out)
{
    jkl_Unsigned n = 0;
    bool neg = false;
    s += std::strspn(s, " \f\n\r\t\v");
    if(*s == '-')
    {
        ++s;
        neg = true;
    }
    else if(*s == '+')
    {
        ++s;
    }
    if(std::isalnum(static_cast<unsigned char>(*s)) == 0)
    {
        return nullptr;
    }
    do
    {
        const int c = static_cast<unsigned char>(*s);
        const int digit = (std::isdigit(c) != 0) ? c - '0' : (std::toupper(c) - 'A') + 10;
        if(digit >= base)
        {
            return nullptr;
        }
        n = n * static_cast<jkl_Unsigned>(base) + static_cast<jkl_Unsigned>(digit);
        ++s;
    } while(std::isalnum(static_cast<unsigned char>(*s)) != 0);
    s += std::strspn(s, " \f\n\r\t\v");
    out = static_cast<jkl_Integer>(neg ? (0U - n) : n);
    return s;
}

int baseTonumber(jkl_State* l)
{
    if(jkl_isnoneornil(l, 2))
    {
        if(jkl_type(l, 1) == JKL_TNUMBER)
        {
            jkl_settop(l, 1);
            return 1;
        }
        size_t len = 0;
        const char* s = jkl_tolstring(l, 1, &len);
        if(s != nullptr && jkl_stringtonumber(l, s) == len + 1)
        {
            return 1;
        }
        jklL_checkany(l, 1);
    }
    else
    {
        const jkl_Integer base = jklL_checkinteger(l, 2);
        jklL_checktype(l, 1, JKL_TSTRING);
        size_t len = 0;
        const char* s = jkl_tolstring(l, 1, &len);
        if(base < 2 || base > 36)
        {
            jklL_argerror(l, 2, "base out of range");
        }
        jkl_Integer n = 0;
        if(strToIntBase(s, static_cast<int>(base), n) == s + len)
        {
            jkl_pushinteger(l, n);
            return 1;
        }
    }
    jkl_pushnil(l);
    return 1;
}

int baseTostring(jkl_State* l)
{
    jklL_checkany(l, 1);
    jklL_tolstring(l, 1, nullptr);
    return 1;
}

int baseType(jkl_State* l)
{
    const int t = jkl_type(l, 1);
    if(t == JKL_TNONE)
    {
        jklL_argerror(l, 1, "value expected");
    }
    jkl_pushstring(l, jkl_typename(l, t));
    return 1;
}

} // namespace

// NOLINTBEGIN(readability-identifier-naming)
int jklopen_base(jkl_State* l)
{
    jkl_pushglobaltable(l);
    static const auto FUNCS
        = std::to_array<jklL_Reg>({{.name = "assert", .func = baseAssert},
                                   {.name = "error", .func = baseError},
                                   {.name = "getmetatable", .func = baseGetmetatable},
                                   {.name = "ipairs", .func = baseIpairs},
                                   {.name = "next", .func = baseNext},
                                   {.name = "pairs", .func = basePairs},
                                   {.name = "print", .func = basePrint},
                                   {.name = "rawequal", .func = baseRawequal},
                                   {.name = "rawlen", .func = baseRawlen},
                                   {.name = "rawget", .func = baseRawget},
                                   {.name = "rawset", .func = baseRawset},
                                   {.name = "select", .func = baseSelect},
                                   {.name = "setmetatable", .func = baseSetmetatable},
                                   {.name = "tonumber", .func = baseTonumber},
                                   {.name = "tostring", .func = baseTostring},
                                   {.name = "type", .func = baseType},
                                   {.name = nullptr, .func = nullptr}});
    jklL_setfuncs(l, FUNCS.data(), 0);
    jkl_pushvalue(l, -1);
    jkl_setfield(l, -2, "_G");
    return 1;
}
// NOLINTEND(readability-identifier-naming)
