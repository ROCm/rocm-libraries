// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jkl base library: assert, error, getmetatable, ipairs, next, pairs, print, rawequal, rawget, rawlen, rawset,
// select, setmetatable, tonumber, tostring, type, _G. Not in jkl: pcall, xpcall, load, loadfile, dofile, require,
// collectgarbage, warn, _VERSION (kernel code has no protected calls, no code loading and no collector control).
#include "jkl/lua_api.h"

#include <array>

#include <cctype>
#include <cstdio>
#include <cstring>
#include <string>

namespace
{

int baseError(lua_State* l)
{
    const lua_Integer level = luaL_optinteger(l, 2, 1);
    lua_settop(l, 1);
    if(lua_type(l, 1) == LUA_TSTRING && level > 0)
    {
        luaL_where(l, static_cast<int>(level));
        lua_pushvalue(l, 1);
        lua_concat(l, 2);
    }
    return lua_error(l);
}

int baseAssert(lua_State* l)
{
    if(lua_toboolean(l, 1) != 0)
    {
        return lua_gettop(l);
    }
    luaL_checkany(l, 1);
    lua_remove(l, 1);
    lua_pushstring(l, "assertion failed!");
    lua_settop(l, 1);
    return baseError(l);
}

int baseGetmetatable(lua_State* l)
{
    luaL_checkany(l, 1);
    if(lua_getmetatable(l, 1) == 0)
    {
        lua_pushnil(l);
        return 1;
    }
    luaL_getmetafield(l, 1, "__metatable");
    return 1;
}

int baseSetmetatable(lua_State* l)
{
    const int t = lua_type(l, 2);
    luaL_checktype(l, 1, LUA_TTABLE);
    if(t != LUA_TNIL && t != LUA_TTABLE)
    {
        luaL_typeerror(l, 2, "nil or table");
    }
    if(luaL_getmetafield(l, 1, "__metatable") != LUA_TNIL)
    {
        return luaL_error(l, "cannot change a protected metatable");
    }
    lua_settop(l, 2);
    lua_setmetatable(l, 1);
    return 1;
}

int baseNext(lua_State* l)
{
    luaL_checktype(l, 1, LUA_TTABLE);
    lua_settop(l, 2);
    if(lua_next(l, 1) != 0)
    {
        return 2;
    }
    lua_pushnil(l);
    return 1;
}

int basePairs(lua_State* l)
{
    luaL_checkany(l, 1);
    if(luaL_getmetafield(l, 1, "__pairs") == LUA_TNIL)
    {
        lua_pushcfunction(l, baseNext);
        lua_pushvalue(l, 1);
        lua_pushnil(l);
    }
    else
    {
        lua_pushvalue(l, 1);
        lua_call(l, 1, 3);
    }
    return 3;
}

int ipairsAux(lua_State* l)
{
    const auto i
        = static_cast<lua_Integer>(static_cast<lua_Unsigned>(luaL_checkinteger(l, 2)) + 1U);
    lua_pushinteger(l, i);
    return lua_geti(l, 1, i) == LUA_TNIL ? 1 : 2;
}

int baseIpairs(lua_State* l)
{
    luaL_checkany(l, 1);
    lua_pushcfunction(l, ipairsAux);
    lua_pushvalue(l, 1);
    lua_pushinteger(l, 0);
    return 3;
}

int basePrint(lua_State* l)
{
    const int n = lua_gettop(l);
    for(int i = 1; i <= n; ++i)
    {
        size_t len = 0;
        const char* s = luaL_tolstring(l, i, &len);
        if(i > 1)
        {
            std::fputc('\t', stdout);
        }
        std::fwrite(s, 1, len, stdout);
        lua_pop(l, 1);
    }
    std::fputc('\n', stdout);
    std::fflush(stdout);
    return 0;
}

int baseRawequal(lua_State* l)
{
    luaL_checkany(l, 1);
    luaL_checkany(l, 2);
    lua_pushboolean(l, lua_rawequal(l, 1, 2));
    return 1;
}

int baseRawlen(lua_State* l)
{
    const int t = lua_type(l, 1);
    if(t != LUA_TTABLE && t != LUA_TSTRING)
    {
        luaL_typeerror(l, 1, "table or string");
    }
    lua_pushinteger(l, static_cast<lua_Integer>(lua_rawlen(l, 1)));
    return 1;
}

int baseRawget(lua_State* l)
{
    luaL_checktype(l, 1, LUA_TTABLE);
    luaL_checkany(l, 2);
    lua_settop(l, 2);
    lua_rawget(l, 1);
    return 1;
}

int baseRawset(lua_State* l)
{
    luaL_checktype(l, 1, LUA_TTABLE);
    luaL_checkany(l, 2);
    luaL_checkany(l, 3);
    lua_settop(l, 3);
    lua_rawset(l, 1);
    return 1;
}

int baseSelect(lua_State* l)
{
    const int n = lua_gettop(l);
    if(lua_type(l, 1) == LUA_TSTRING && *lua_tostring(l, 1) == '#')
    {
        lua_pushinteger(l, n - 1);
        return 1;
    }
    lua_Integer i = luaL_checkinteger(l, 1);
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
        luaL_argerror(l, 1, "index out of range");
    }
    return n - static_cast<int>(i);
}

// A numeral in `base` (2..36): optional spaces and '-', digits, optional spaces; the end of the numeral or null.
const char* strToIntBase(const char* s, int base, lua_Integer& out)
{
    lua_Unsigned n = 0;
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
        n = n * static_cast<lua_Unsigned>(base) + static_cast<lua_Unsigned>(digit);
        ++s;
    } while(std::isalnum(static_cast<unsigned char>(*s)) != 0);
    s += std::strspn(s, " \f\n\r\t\v");
    out = static_cast<lua_Integer>(neg ? (0U - n) : n);
    return s;
}

int baseTonumber(lua_State* l)
{
    if(lua_isnoneornil(l, 2))
    {
        if(lua_type(l, 1) == LUA_TNUMBER)
        {
            lua_settop(l, 1);
            return 1;
        }
        size_t len = 0;
        const char* s = lua_tolstring(l, 1, &len);
        if(s != nullptr && lua_stringtonumber(l, s) == len + 1)
        {
            return 1;
        }
        luaL_checkany(l, 1);
    }
    else
    {
        const lua_Integer base = luaL_checkinteger(l, 2);
        luaL_checktype(l, 1, LUA_TSTRING);
        size_t len = 0;
        const char* s = lua_tolstring(l, 1, &len);
        if(base < 2 || base > 36)
        {
            luaL_argerror(l, 2, "base out of range");
        }
        lua_Integer n = 0;
        if(strToIntBase(s, static_cast<int>(base), n) == s + len)
        {
            lua_pushinteger(l, n);
            return 1;
        }
    }
    lua_pushnil(l);
    return 1;
}

int baseTostring(lua_State* l)
{
    luaL_checkany(l, 1);
    luaL_tolstring(l, 1, nullptr);
    return 1;
}

int baseType(lua_State* l)
{
    const int t = lua_type(l, 1);
    if(t == LUA_TNONE)
    {
        luaL_argerror(l, 1, "value expected");
    }
    lua_pushstring(l, lua_typename(l, t));
    return 1;
}

} // namespace

// NOLINTBEGIN(readability-identifier-naming)
int luaopen_base(lua_State* l)
{
    lua_pushglobaltable(l);
    static const auto FUNCS
        = std::to_array<luaL_Reg>({{.name = "assert", .func = baseAssert},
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
    luaL_setfuncs(l, FUNCS.data(), 0);
    lua_pushvalue(l, -1);
    lua_setfield(l, -2, "_G");
    return 1;
}
// NOLINTEND(readability-identifier-naming)
