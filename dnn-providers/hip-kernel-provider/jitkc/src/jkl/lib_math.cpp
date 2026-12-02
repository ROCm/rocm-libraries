// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jkl math library: abs, acos, asin, atan, ceil, cos, exp, floor, fmod, huge, log, max, maxinteger, min,
// mininteger, modf, pi, sin, sqrt, tan, tointeger, type, ult. Not in jkl: random, randomseed (kernel code is
// deterministic).
#include "jkl/lua_api.h"

#include <array>

#include "jkl/number.h"

#include <cmath>
#include <limits>
#include <numbers>

namespace
{

void pushNumInt(lua_State* l, lua_Number d)
{
    int64_t n = 0;
    if(jitkc::jkl::floatToInt(d, n, jitkc::jkl::F2I::EXACT))
    {
        lua_pushinteger(l, n);
    }
    else
    {
        lua_pushnumber(l, d);
    }
}

int mathAbs(lua_State* l)
{
    if(lua_isinteger(l, 1) != 0)
    {
        lua_Integer n = lua_tointeger(l, 1);
        if(n < 0)
        {
            n = static_cast<lua_Integer>(0U - static_cast<lua_Unsigned>(n));
        }
        lua_pushinteger(l, n);
    }
    else
    {
        lua_pushnumber(l, std::fabs(luaL_checknumber(l, 1)));
    }
    return 1;
}

int mathFloor(lua_State* l)
{
    if(lua_isinteger(l, 1) != 0)
    {
        lua_settop(l, 1);
    }
    else
    {
        pushNumInt(l, std::floor(luaL_checknumber(l, 1)));
    }
    return 1;
}

int mathCeil(lua_State* l)
{
    if(lua_isinteger(l, 1) != 0)
    {
        lua_settop(l, 1);
    }
    else
    {
        pushNumInt(l, std::ceil(luaL_checknumber(l, 1)));
    }
    return 1;
}

int mathFmod(lua_State* l)
{
    if(lua_isinteger(l, 1) != 0 && lua_isinteger(l, 2) != 0)
    {
        const lua_Integer d = lua_tointeger(l, 2);
        if(static_cast<lua_Unsigned>(d) + 1U <= 1U)
        {
            if(d == 0)
            {
                luaL_argerror(l, 2, "zero");
            }
            lua_pushinteger(l, 0);
        }
        else
        {
            lua_pushinteger(l, lua_tointeger(l, 1) % d);
        }
    }
    else
    {
        lua_pushnumber(l, std::fmod(luaL_checknumber(l, 1), luaL_checknumber(l, 2)));
    }
    return 1;
}

int mathModf(lua_State* l)
{
    if(lua_isinteger(l, 1) != 0)
    {
        lua_settop(l, 1);
        lua_pushnumber(l, 0);
    }
    else
    {
        const lua_Number n = luaL_checknumber(l, 1);
        const lua_Number ip = n < 0 ? std::ceil(n) : std::floor(n);
        pushNumInt(l, ip);
        lua_pushnumber(l, n == ip ? 0.0 : n - ip);
    }
    return 2;
}

int mathMin(lua_State* l)
{
    const int n = lua_gettop(l);
    int imin = 1;
    if(n < 1)
    {
        luaL_argerror(l, 1, "value expected");
    }
    for(int i = 2; i <= n; ++i)
    {
        if(lua_compare(l, i, imin, LUA_OPLT) != 0)
        {
            imin = i;
        }
    }
    lua_pushvalue(l, imin);
    return 1;
}

int mathMax(lua_State* l)
{
    const int n = lua_gettop(l);
    int imax = 1;
    if(n < 1)
    {
        luaL_argerror(l, 1, "value expected");
    }
    for(int i = 2; i <= n; ++i)
    {
        if(lua_compare(l, imax, i, LUA_OPLT) != 0)
        {
            imax = i;
        }
    }
    lua_pushvalue(l, imax);
    return 1;
}

int mathToint(lua_State* l)
{
    int valid = 0;
    const lua_Integer n = lua_tointegerx(l, 1, &valid);
    if(valid != 0)
    {
        lua_pushinteger(l, n);
    }
    else
    {
        luaL_checkany(l, 1);
        lua_pushnil(l);
    }
    return 1;
}

int mathType(lua_State* l)
{
    if(lua_type(l, 1) == LUA_TNUMBER)
    {
        lua_pushstring(l, lua_isinteger(l, 1) != 0 ? "integer" : "float");
    }
    else
    {
        luaL_checkany(l, 1);
        lua_pushnil(l);
    }
    return 1;
}

int mathUlt(lua_State* l)
{
    const lua_Integer a = luaL_checkinteger(l, 1);
    const lua_Integer b = luaL_checkinteger(l, 2);
    lua_pushboolean(l, static_cast<lua_Unsigned>(a) < static_cast<lua_Unsigned>(b) ? 1 : 0);
    return 1;
}

int mathLog(lua_State* l)
{
    const lua_Number x = luaL_checknumber(l, 1);
    lua_Number res = 0;
    if(lua_isnoneornil(l, 2))
    {
        res = std::log(x);
    }
    else
    {
        const lua_Number base = luaL_checknumber(l, 2);
        if(base == 2.0)
        {
            res = std::log2(x);
        }
        else if(base == 10.0)
        {
            res = std::log10(x);
        }
        else
        {
            res = std::log(x) / std::log(base);
        }
    }
    lua_pushnumber(l, res);
    return 1;
}

template <double (*F)(double)>
int mathUnary(lua_State* l)
{
    lua_pushnumber(l, F(luaL_checknumber(l, 1)));
    return 1;
}

double cexp(double x)
{
    return std::exp(x);
}
double csqrt(double x)
{
    return std::sqrt(x);
}
double csin(double x)
{
    return std::sin(x);
}
double ccos(double x)
{
    return std::cos(x);
}
double ctan(double x)
{
    return std::tan(x);
}
double casin(double x)
{
    return std::asin(x);
}
double cacos(double x)
{
    return std::acos(x);
}

int mathAtan(lua_State* l)
{
    const lua_Number y = luaL_checknumber(l, 1);
    const lua_Number x = luaL_optnumber(l, 2, 1);
    lua_pushnumber(l, std::atan2(y, x));
    return 1;
}

} // namespace

// NOLINTBEGIN(readability-identifier-naming)
int luaopen_math(lua_State* l)
{
    static const auto FUNCS = std::to_array<luaL_Reg>(
        {{.name = "abs", .func = mathAbs},           {.name = "ceil", .func = mathCeil},
         {.name = "floor", .func = mathFloor},       {.name = "fmod", .func = mathFmod},
         {.name = "modf", .func = mathModf},         {.name = "max", .func = mathMax},
         {.name = "min", .func = mathMin},           {.name = "tointeger", .func = mathToint},
         {.name = "type", .func = mathType},         {.name = "ult", .func = mathUlt},
         {.name = "log", .func = mathLog},           {.name = "exp", .func = mathUnary<cexp>},
         {.name = "sqrt", .func = mathUnary<csqrt>}, {.name = "sin", .func = mathUnary<csin>},
         {.name = "cos", .func = mathUnary<ccos>},   {.name = "tan", .func = mathUnary<ctan>},
         {.name = "asin", .func = mathUnary<casin>}, {.name = "acos", .func = mathUnary<cacos>},
         {.name = "atan", .func = mathAtan},         {.name = nullptr, .func = nullptr}});
    lua_createtable(l, 0, 24);
    luaL_setfuncs(l, FUNCS.data(), 0);
    lua_pushnumber(l, std::numbers::pi);
    lua_setfield(l, -2, "pi");
    lua_pushnumber(l, HUGE_VAL);
    lua_setfield(l, -2, "huge");
    lua_pushinteger(l, std::numeric_limits<lua_Integer>::max());
    lua_setfield(l, -2, "maxinteger");
    lua_pushinteger(l, std::numeric_limits<lua_Integer>::min());
    lua_setfield(l, -2, "mininteger");
    return 1;
}
// NOLINTEND(readability-identifier-naming)
