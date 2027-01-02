// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jkl math library: abs, acos, asin, atan, ceil, cos, exp, floor, fmod, huge, log, max, maxinteger, min,
// mininteger, modf, pi, sin, sqrt, tan, tointeger, type, ult. Not in jkl: random, randomseed (kernel code is
// deterministic).
#include "jkl/api.h"

#include <array>

#include "jkl/number.h"

#include <cmath>
#include <limits>
#include <numbers>

namespace
{

void pushNumInt(jkl_State* l, jkl_Number d)
{
    int64_t n = 0;
    if(jitkc::jkl::floatToInt(d, n, jitkc::jkl::F2I::EXACT))
    {
        jkl_pushinteger(l, n);
    }
    else
    {
        jkl_pushnumber(l, d);
    }
}

int mathAbs(jkl_State* l)
{
    if(jkl_isinteger(l, 1) != 0)
    {
        jkl_Integer n = jkl_tointeger(l, 1);
        if(n < 0)
        {
            n = static_cast<jkl_Integer>(0U - static_cast<jkl_Unsigned>(n));
        }
        jkl_pushinteger(l, n);
    }
    else
    {
        jkl_pushnumber(l, std::fabs(jklL_checknumber(l, 1)));
    }
    return 1;
}

int mathFloor(jkl_State* l)
{
    if(jkl_isinteger(l, 1) != 0)
    {
        jkl_settop(l, 1);
    }
    else
    {
        pushNumInt(l, std::floor(jklL_checknumber(l, 1)));
    }
    return 1;
}

int mathCeil(jkl_State* l)
{
    if(jkl_isinteger(l, 1) != 0)
    {
        jkl_settop(l, 1);
    }
    else
    {
        pushNumInt(l, std::ceil(jklL_checknumber(l, 1)));
    }
    return 1;
}

int mathFmod(jkl_State* l)
{
    if(jkl_isinteger(l, 1) != 0 && jkl_isinteger(l, 2) != 0)
    {
        const jkl_Integer d = jkl_tointeger(l, 2);
        if(static_cast<jkl_Unsigned>(d) + 1U <= 1U)
        {
            if(d == 0)
            {
                jklL_argerror(l, 2, "zero");
            }
            jkl_pushinteger(l, 0);
        }
        else
        {
            jkl_pushinteger(l, jkl_tointeger(l, 1) % d);
        }
    }
    else
    {
        jkl_pushnumber(l, std::fmod(jklL_checknumber(l, 1), jklL_checknumber(l, 2)));
    }
    return 1;
}

int mathModf(jkl_State* l)
{
    if(jkl_isinteger(l, 1) != 0)
    {
        jkl_settop(l, 1);
        jkl_pushnumber(l, 0);
    }
    else
    {
        const jkl_Number n = jklL_checknumber(l, 1);
        const jkl_Number ip = n < 0 ? std::ceil(n) : std::floor(n);
        pushNumInt(l, ip);
        jkl_pushnumber(l, n == ip ? 0.0 : n - ip);
    }
    return 2;
}

int mathMin(jkl_State* l)
{
    const int n = jkl_gettop(l);
    int imin = 1;
    if(n < 1)
    {
        jklL_argerror(l, 1, "value expected");
    }
    for(int i = 2; i <= n; ++i)
    {
        if(jkl_compare(l, i, imin, JKL_OPLT) != 0)
        {
            imin = i;
        }
    }
    jkl_pushvalue(l, imin);
    return 1;
}

int mathMax(jkl_State* l)
{
    const int n = jkl_gettop(l);
    int imax = 1;
    if(n < 1)
    {
        jklL_argerror(l, 1, "value expected");
    }
    for(int i = 2; i <= n; ++i)
    {
        if(jkl_compare(l, imax, i, JKL_OPLT) != 0)
        {
            imax = i;
        }
    }
    jkl_pushvalue(l, imax);
    return 1;
}

int mathToint(jkl_State* l)
{
    int valid = 0;
    const jkl_Integer n = jkl_tointegerx(l, 1, &valid);
    if(valid != 0)
    {
        jkl_pushinteger(l, n);
    }
    else
    {
        jklL_checkany(l, 1);
        jkl_pushnil(l);
    }
    return 1;
}

int mathType(jkl_State* l)
{
    if(jkl_type(l, 1) == JKL_TNUMBER)
    {
        jkl_pushstring(l, jkl_isinteger(l, 1) != 0 ? "integer" : "float");
    }
    else
    {
        jklL_checkany(l, 1);
        jkl_pushnil(l);
    }
    return 1;
}

int mathUlt(jkl_State* l)
{
    const jkl_Integer a = jklL_checkinteger(l, 1);
    const jkl_Integer b = jklL_checkinteger(l, 2);
    jkl_pushboolean(l, static_cast<jkl_Unsigned>(a) < static_cast<jkl_Unsigned>(b) ? 1 : 0);
    return 1;
}

int mathLog(jkl_State* l)
{
    const jkl_Number x = jklL_checknumber(l, 1);
    jkl_Number res = 0;
    if(jkl_isnoneornil(l, 2))
    {
        res = std::log(x);
    }
    else
    {
        const jkl_Number base = jklL_checknumber(l, 2);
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
    jkl_pushnumber(l, res);
    return 1;
}

template <double (*F)(double)>
int mathUnary(jkl_State* l)
{
    jkl_pushnumber(l, F(jklL_checknumber(l, 1)));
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

int mathAtan(jkl_State* l)
{
    const jkl_Number y = jklL_checknumber(l, 1);
    const jkl_Number x = jklL_optnumber(l, 2, 1);
    jkl_pushnumber(l, std::atan2(y, x));
    return 1;
}

} // namespace

// NOLINTBEGIN(readability-identifier-naming)
int jklopen_math(jkl_State* l)
{
    static const auto FUNCS = std::to_array<jklL_Reg>(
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
    jkl_createtable(l, 0, 24);
    jklL_setfuncs(l, FUNCS.data(), 0);
    jkl_pushnumber(l, std::numbers::pi);
    jkl_setfield(l, -2, "pi");
    jkl_pushnumber(l, HUGE_VAL);
    jkl_setfield(l, -2, "huge");
    jkl_pushinteger(l, std::numeric_limits<jkl_Integer>::max());
    jkl_setfield(l, -2, "maxinteger");
    jkl_pushinteger(l, std::numeric_limits<jkl_Integer>::min());
    jkl_setfield(l, -2, "mininteger");
    return 1;
}
// NOLINTEND(readability-identifier-naming)
