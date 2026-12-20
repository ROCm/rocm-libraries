// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jkl table library: concat, insert, move, pack, remove, sort (sort_lua_derived.cpp), unpack.
#include "jkl/api.h"
#include "jkl/interp.h"
#include "jkl/lib.h"

#include <algorithm>
#include <array>

#include <climits>
#include <string>

namespace
{

// The table argument: a table, or a value whose metatable gives the needed fields.
jkl_Integer tableLen(jkl_State* l, int arg, bool read, bool write)
{
    if(jkl_type(l, arg) != JKL_TTABLE)
    {
        bool ok = jkl_getmetatable(l, arg) != 0;
        int pushed = ok ? 1 : 0;
        const auto has = [&](const char* key) {
            jkl_pushstring(l, key);
            ++pushed;
            return jkl_rawget(l, -pushed) != JKL_TNIL;
        };
        ok = ok && (!read || has("__index")) && (!write || has("__newindex")) && has("__len");
        jkl_pop(l, pushed);
        if(!ok)
        {
            jklL_checktype(l, arg, JKL_TTABLE);
        }
    }
    return jklL_len(l, arg);
}

int tblConcat(jkl_State* l)
{
    jkl_Integer last = tableLen(l, 1, true, false);
    size_t lsep = 0;
    const char* sep = jklL_optlstring(l, 2, "", &lsep);
    jkl_Integer i = jklL_optinteger(l, 3, 1);
    last = jklL_optinteger(l, 4, last);
    std::string b;
    const auto add = [&](jkl_Integer k) {
        jkl_step(l);
        jkl_geti(l, 1, k);
        if(jkl_isstring(l, -1) == 0)
        {
            jklL_error(l,
                       "invalid value (%s) at index %I in table for 'concat'",
                       jklL_typename(l, -1),
                       static_cast<long long>(k));
        }
        size_t len = 0;
        const char* s = jkl_tolstring(l, -1, &len);
        // Elements may share one string, so the result can be far larger than the budget holds: each growth of
        // the buffer is checked against the budgeted allocator first.
        if(b.size() + len + lsep > b.capacity())
        {
            const size_t grown = std::max(b.size() + len + lsep, b.capacity() * 2);
            l->allocCheck(grown);
            b.reserve(grown);
        }
        b.append(s, len);
        jkl_pop(l, 1);
    };
    for(; i < last; ++i)
    {
        add(i);
        b.append(sep, lsep);
    }
    if(i == last)
    {
        add(i);
    }
    jkl_pushlstring(l, b.data(), b.size());
    return 1;
}

int tblInsert(jkl_State* l)
{
    const auto e
        = static_cast<jkl_Integer>(static_cast<jkl_Unsigned>(tableLen(l, 1, true, true)) + 1U);
    jkl_Integer pos = 0;
    switch(jkl_gettop(l))
    {
    case 2:
        pos = e;
        break;
    case 3:
    {
        pos = jklL_checkinteger(l, 2);
        if(!(static_cast<jkl_Unsigned>(pos) - 1U < static_cast<jkl_Unsigned>(e)))
        {
            jklL_argerror(l, 2, "position out of bounds");
        }
        for(jkl_Integer i = e; i > pos; --i)
        {
            jkl_step(l);
            jkl_geti(l, 1, i - 1);
            jkl_seti(l, 1, i);
        }
        break;
    }
    default:
        return jklL_error(l, "wrong number of arguments to 'insert'");
    }
    jkl_seti(l, 1, pos);
    return 0;
}

int tblRemove(jkl_State* l)
{
    const jkl_Integer size = tableLen(l, 1, true, true);
    jkl_Integer pos = jklL_optinteger(l, 2, size);
    if(pos != size && !(static_cast<jkl_Unsigned>(pos) - 1U <= static_cast<jkl_Unsigned>(size)))
    {
        jklL_argerror(l, 2, "position out of bounds");
    }
    jkl_geti(l, 1, pos);
    for(; pos < size; ++pos)
    {
        jkl_step(l);
        jkl_geti(l, 1, pos + 1);
        jkl_seti(l, 1, pos);
    }
    jkl_pushnil(l);
    jkl_seti(l, 1, pos);
    return 1;
}

int tblMove(jkl_State* l)
{
    const jkl_Integer f = jklL_checkinteger(l, 2);
    const jkl_Integer e = jklL_checkinteger(l, 3);
    const jkl_Integer t = jklL_checkinteger(l, 4);
    const int tt = jkl_isnoneornil(l, 5) ? 1 : 5;
    jklL_checktype(l, 1, JKL_TTABLE);
    jklL_checktype(l, tt, JKL_TTABLE);
    if(e >= f)
    {
        if(f <= 0 && e >= LLONG_MAX + f)
        {
            jklL_argerror(l, 3, "too many elements to move");
        }
        const jkl_Integer n = e - f + 1;
        if(!(t <= LLONG_MAX - n + 1))
        {
            jklL_argerror(l, 4, "destination wrap around");
        }
        if(t > e || t <= f || (tt != 1 && jkl_rawequal(l, 1, tt) == 0))
        {
            for(jkl_Integer i = 0; i < n; ++i)
            {
                jkl_step(l);
                jkl_geti(l, 1, f + i);
                jkl_seti(l, tt, t + i);
            }
        }
        else
        {
            for(jkl_Integer i = n - 1; i >= 0; --i)
            {
                jkl_step(l);
                jkl_geti(l, 1, f + i);
                jkl_seti(l, tt, t + i);
            }
        }
    }
    jkl_pushvalue(l, tt);
    return 1;
}

int tblPack(jkl_State* l)
{
    const int n = jkl_gettop(l);
    jkl_createtable(l, n, 1);
    jkl_insert(l, 1);
    for(int i = n; i >= 1; --i)
    {
        jkl_seti(l, 1, i);
    }
    jkl_pushinteger(l, n);
    jkl_setfield(l, 1, "n");
    return 1;
}

int tblUnpack(jkl_State* l)
{
    jkl_Integer i = jklL_optinteger(l, 2, 1);
    const jkl_Integer e = jkl_isnoneornil(l, 3) ? jklL_len(l, 1) : jklL_checkinteger(l, 3);
    if(i > e)
    {
        return 0;
    }
    // e - i before the + 1, as in Lua: the full integer range would wrap n to 0.
    const jkl_Unsigned n = static_cast<jkl_Unsigned>(e) - static_cast<jkl_Unsigned>(i);
    if(n >= static_cast<unsigned int>(INT_MAX) || jkl_checkstack(l, static_cast<int>(n + 1U)) == 0)
    {
        return jklL_error(l, "too many results to unpack");
    }
    l->chargeSteps(static_cast<size_t>(n) + 1U); // one step per value
    for(; i < e; ++i)
    {
        jkl_geti(l, 1, i);
    }
    jkl_geti(l, 1, e);
    return static_cast<int>(n + 1U);
}

} // namespace

// NOLINTBEGIN(readability-identifier-naming)
int jklopen_table(jkl_State* l)
{
    static const auto FUNCS
        = std::to_array<jklL_Reg>({{.name = "concat", .func = tblConcat},
                                   {.name = "insert", .func = tblInsert},
                                   {.name = "pack", .func = tblPack},
                                   {.name = "unpack", .func = tblUnpack},
                                   {.name = "remove", .func = tblRemove},
                                   {.name = "move", .func = tblMove},
                                   {.name = "sort", .func = jitkc::jkl::tableSort},
                                   {.name = nullptr, .func = nullptr}});
    jkl_createtable(l, 0, 7);
    jklL_setfuncs(l, FUNCS.data(), 0);
    return 1;
}
// NOLINTEND(readability-identifier-naming)
