// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jkl table library: concat, insert, move, pack, remove, sort (sort_lua_derived.cpp), unpack.
#include "jkl/lib.h"
#include "jkl/lua_api.h"

#include <array>

#include <climits>
#include <string>

namespace
{

// The table argument: a table, or a value whose metatable gives the needed fields.
lua_Integer tableLen(lua_State* l, int arg, bool read, bool write)
{
    if(lua_type(l, arg) != LUA_TTABLE)
    {
        bool ok = lua_getmetatable(l, arg) != 0;
        int pushed = ok ? 1 : 0;
        const auto has = [&](const char* key) {
            lua_pushstring(l, key);
            ++pushed;
            return lua_rawget(l, -pushed) != LUA_TNIL;
        };
        ok = ok && (!read || has("__index")) && (!write || has("__newindex")) && has("__len");
        lua_pop(l, pushed);
        if(!ok)
        {
            luaL_checktype(l, arg, LUA_TTABLE);
        }
    }
    return luaL_len(l, arg);
}

int tblConcat(lua_State* l)
{
    lua_Integer last = tableLen(l, 1, true, false);
    size_t lsep = 0;
    const char* sep = luaL_optlstring(l, 2, "", &lsep);
    lua_Integer i = luaL_optinteger(l, 3, 1);
    last = luaL_optinteger(l, 4, last);
    std::string b;
    const auto add = [&](lua_Integer k) {
        lua_geti(l, 1, k);
        if(lua_isstring(l, -1) == 0)
        {
            luaL_error(l,
                       "invalid value (%s) at index %I in table for 'concat'",
                       luaL_typename(l, -1),
                       static_cast<long long>(k));
        }
        size_t len = 0;
        const char* s = lua_tolstring(l, -1, &len);
        b.append(s, len);
        lua_pop(l, 1);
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
    lua_pushlstring(l, b.data(), b.size());
    return 1;
}

int tblInsert(lua_State* l)
{
    const auto e
        = static_cast<lua_Integer>(static_cast<lua_Unsigned>(tableLen(l, 1, true, true)) + 1U);
    lua_Integer pos = 0;
    switch(lua_gettop(l))
    {
    case 2:
        pos = e;
        break;
    case 3:
    {
        pos = luaL_checkinteger(l, 2);
        if(!(static_cast<lua_Unsigned>(pos) - 1U < static_cast<lua_Unsigned>(e)))
        {
            luaL_argerror(l, 2, "position out of bounds");
        }
        for(lua_Integer i = e; i > pos; --i)
        {
            lua_geti(l, 1, i - 1);
            lua_seti(l, 1, i);
        }
        break;
    }
    default:
        return luaL_error(l, "wrong number of arguments to 'insert'");
    }
    lua_seti(l, 1, pos);
    return 0;
}

int tblRemove(lua_State* l)
{
    const lua_Integer size = tableLen(l, 1, true, true);
    lua_Integer pos = luaL_optinteger(l, 2, size);
    if(pos != size && !(static_cast<lua_Unsigned>(pos) - 1U <= static_cast<lua_Unsigned>(size)))
    {
        luaL_argerror(l, 2, "position out of bounds");
    }
    lua_geti(l, 1, pos);
    for(; pos < size; ++pos)
    {
        lua_geti(l, 1, pos + 1);
        lua_seti(l, 1, pos);
    }
    lua_pushnil(l);
    lua_seti(l, 1, pos);
    return 1;
}

int tblMove(lua_State* l)
{
    const lua_Integer f = luaL_checkinteger(l, 2);
    const lua_Integer e = luaL_checkinteger(l, 3);
    const lua_Integer t = luaL_checkinteger(l, 4);
    const int tt = lua_isnoneornil(l, 5) ? 1 : 5;
    luaL_checktype(l, 1, LUA_TTABLE);
    luaL_checktype(l, tt, LUA_TTABLE);
    if(e >= f)
    {
        if(f <= 0 && e >= LLONG_MAX + f)
        {
            luaL_argerror(l, 3, "too many elements to move");
        }
        const lua_Integer n = e - f + 1;
        if(!(t <= LLONG_MAX - n + 1))
        {
            luaL_argerror(l, 4, "destination wrap around");
        }
        if(t > e || t <= f || (tt != 1 && lua_rawequal(l, 1, tt) == 0))
        {
            for(lua_Integer i = 0; i < n; ++i)
            {
                lua_geti(l, 1, f + i);
                lua_seti(l, tt, t + i);
            }
        }
        else
        {
            for(lua_Integer i = n - 1; i >= 0; --i)
            {
                lua_geti(l, 1, f + i);
                lua_seti(l, tt, t + i);
            }
        }
    }
    lua_pushvalue(l, tt);
    return 1;
}

int tblPack(lua_State* l)
{
    const int n = lua_gettop(l);
    lua_createtable(l, n, 1);
    lua_insert(l, 1);
    for(int i = n; i >= 1; --i)
    {
        lua_seti(l, 1, i);
    }
    lua_pushinteger(l, n);
    lua_setfield(l, 1, "n");
    return 1;
}

int tblUnpack(lua_State* l)
{
    lua_Integer i = luaL_optinteger(l, 2, 1);
    const lua_Integer e = lua_isnoneornil(l, 3) ? luaL_len(l, 1) : luaL_checkinteger(l, 3);
    if(i > e)
    {
        return 0;
    }
    const lua_Unsigned n = static_cast<lua_Unsigned>(e) - static_cast<lua_Unsigned>(i) + 1U;
    if(n > static_cast<unsigned int>(INT_MAX) || lua_checkstack(l, static_cast<int>(n)) == 0)
    {
        return luaL_error(l, "too many results to unpack");
    }
    for(; i < e; ++i)
    {
        lua_geti(l, 1, i);
    }
    lua_geti(l, 1, e);
    return static_cast<int>(n);
}

} // namespace

// NOLINTBEGIN(readability-identifier-naming)
int luaopen_table(lua_State* l)
{
    static const auto FUNCS
        = std::to_array<luaL_Reg>({{.name = "concat", .func = tblConcat},
                                   {.name = "insert", .func = tblInsert},
                                   {.name = "pack", .func = tblPack},
                                   {.name = "unpack", .func = tblUnpack},
                                   {.name = "remove", .func = tblRemove},
                                   {.name = "move", .func = tblMove},
                                   {.name = "sort", .func = jitkc::jkl::tableSort},
                                   {.name = nullptr, .func = nullptr}});
    lua_createtable(l, 0, 7);
    luaL_setfuncs(l, FUNCS.data(), 0);
    return 1;
}
// NOLINTEND(readability-identifier-naming)
