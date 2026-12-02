// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The jkl embedding API: the stack-based host interface front/lua_front.cpp uses (and the jkl libraries are
// written in), with the names and the behavior of the Lua 5.4 C API functions it covers, so the jitkc front
// end builds unchanged against either implementation. Only what jitkc uses is here.
//
// Stack indices: 1.. from the bottom of the running function's frame, -1.. from the top, JKL_REGISTRYINDEX for
// the registry. Errors (lua_error, luaL_error, a failing operation) unwind to the innermost lua_pcall as C++
// exceptions, so C++ locals in host functions are destroyed.
#pragma once

#include <cstdarg>
#include <cstddef>
#include <cstdint>

namespace jitkc::jkl
{
class State;
} // namespace jitkc::jkl

// NOLINTBEGIN(readability-identifier-naming): the names are the API's, so lua_front.cpp builds against either.

using lua_State = jitkc::jkl::State;
using lua_Integer = int64_t;
using lua_Unsigned = uint64_t;
using lua_Number = double;
using lua_CFunction = int (*)(lua_State*);
using lua_Alloc = void* (*)(void* ud, void* ptr, size_t osize, size_t nsize);

constexpr int LUA_OK = 0;
constexpr int LUA_YIELD = 1;
constexpr int LUA_ERRRUN = 2;
constexpr int LUA_ERRSYNTAX = 3;
constexpr int LUA_ERRMEM = 4;
constexpr int LUA_ERRERR = 5;

constexpr int LUA_TNONE = -1;
constexpr int LUA_TNIL = 0;
constexpr int LUA_TBOOLEAN = 1;
constexpr int LUA_TLIGHTUSERDATA = 2;
constexpr int LUA_TNUMBER = 3;
constexpr int LUA_TSTRING = 4;
constexpr int LUA_TTABLE = 5;
constexpr int LUA_TFUNCTION = 6;
constexpr int LUA_TUSERDATA = 7;

constexpr int LUA_MULTRET = -1;
constexpr int LUA_REGISTRYINDEX = -1001000;
constexpr int LUA_RIDX_GLOBALS = 2;
constexpr int LUA_MINSTACK = 20;

constexpr int LUA_OPADD = 0;
constexpr int LUA_OPSUB = 1;
constexpr int LUA_OPMUL = 2;
constexpr int LUA_OPMOD = 3;
constexpr int LUA_OPPOW = 4;
constexpr int LUA_OPDIV = 5;
constexpr int LUA_OPIDIV = 6;
constexpr int LUA_OPBAND = 7;
constexpr int LUA_OPBOR = 8;
constexpr int LUA_OPBXOR = 9;
constexpr int LUA_OPSHL = 10;
constexpr int LUA_OPSHR = 11;
constexpr int LUA_OPUNM = 12;
constexpr int LUA_OPBNOT = 13;
constexpr int LUA_OPEQ = 0;
constexpr int LUA_OPLT = 1;
constexpr int LUA_OPLE = 2;

constexpr int LUA_HOOKCOUNT = 3;
constexpr int LUA_MASKCOUNT = 1 << LUA_HOOKCOUNT;

constexpr const char* LUA_GNAME = "_G";
constexpr const char* LUA_LOADED_TABLE = "_LOADED";
constexpr const char* LUA_TABLIBNAME = "table";
constexpr const char* LUA_STRLIBNAME = "string";
constexpr const char* LUA_MATHLIBNAME = "math";
constexpr int LUA_IDSIZE = 60;

struct lua_Debug
{
    int event = 0;
    const char* name = nullptr;
    const char* namewhat = "";
    const char* what = "";
    const char* source = "";
    size_t srclen = 0;
    int currentline = -1;
    int linedefined = -1;
    int lastlinedefined = -1;
    unsigned char nups = 0;
    unsigned char nparams = 0;
    char isvararg = 0;
    char istailcall = 0;
    // NOLINTNEXTLINE(modernize-avoid-c-arrays): the API's field; the front end reads it as a C string
    char short_src[LUA_IDSIZE] = {};
    size_t i_ci = 0; // the frame (private)
};
using lua_Hook = void (*)(lua_State*, lua_Debug*);

struct luaL_Reg
{
    const char* name;
    lua_CFunction func;
};

// ---- state
lua_State* lua_newstate(lua_Alloc f, void* ud);
void lua_close(lua_State* l);
lua_Alloc lua_getallocf(lua_State* l, void** ud);
void lua_sethook(lua_State* l, lua_Hook f, int eventMask, int instructions);

// ---- stack
int lua_absindex(lua_State* l, int idx);
int lua_gettop(lua_State* l);
void lua_settop(lua_State* l, int idx);
void lua_pushvalue(lua_State* l, int idx);
void lua_rotate(lua_State* l, int idx, int n);
void lua_copy(lua_State* l, int from, int to);
int lua_checkstack(lua_State* l, int n);
void lua_insert(lua_State* l, int idx);
void lua_remove(lua_State* l, int idx);
void lua_replace(lua_State* l, int idx);
inline void lua_pop(lua_State* l, int n)
{
    lua_settop(l, -n - 1);
}

// ---- access
int lua_type(lua_State* l, int idx);
const char* lua_typename(lua_State* l, int tp);
int lua_isnumber(lua_State* l, int idx);
int lua_isstring(lua_State* l, int idx);
int lua_isinteger(lua_State* l, int idx);
int lua_iscfunction(lua_State* l, int idx);
lua_Number lua_tonumberx(lua_State* l, int idx, int* isnum);
lua_Integer lua_tointegerx(lua_State* l, int idx, int* isnum);
int lua_toboolean(lua_State* l, int idx);
const char* lua_tolstring(lua_State* l, int idx, size_t* len);
lua_Unsigned lua_rawlen(lua_State* l, int idx);
void* lua_touserdata(lua_State* l, int idx);
const void* lua_topointer(lua_State* l, int idx);
int lua_rawequal(lua_State* l, int a, int b);
int lua_compare(lua_State* l, int a, int b, int op);
void lua_arith(lua_State* l, int op);
inline lua_Number lua_tonumber(lua_State* l, int idx)
{
    return lua_tonumberx(l, idx, nullptr);
}
inline lua_Integer lua_tointeger(lua_State* l, int idx)
{
    return lua_tointegerx(l, idx, nullptr);
}
inline const char* lua_tostring(lua_State* l, int idx)
{
    return lua_tolstring(l, idx, nullptr);
}
inline bool lua_isfunction(lua_State* l, int idx)
{
    return lua_type(l, idx) == LUA_TFUNCTION;
}
inline bool lua_istable(lua_State* l, int idx)
{
    return lua_type(l, idx) == LUA_TTABLE;
}
inline bool lua_isnil(lua_State* l, int idx)
{
    return lua_type(l, idx) == LUA_TNIL;
}
inline bool lua_isboolean(lua_State* l, int idx)
{
    return lua_type(l, idx) == LUA_TBOOLEAN;
}
inline bool lua_isnone(lua_State* l, int idx)
{
    return lua_type(l, idx) == LUA_TNONE;
}
inline bool lua_isnoneornil(lua_State* l, int idx)
{
    return lua_type(l, idx) <= 0;
}

// ---- push
void lua_pushnil(lua_State* l);
void lua_pushnumber(lua_State* l, lua_Number n);
void lua_pushinteger(lua_State* l, lua_Integer n);
const char* lua_pushlstring(lua_State* l, const char* s, size_t len);
const char* lua_pushstring(lua_State* l, const char* s);
const char* lua_pushvfstring(lua_State* l, const char* fmt, va_list argp);
const char* lua_pushfstring(lua_State* l, const char* fmt, ...);
void lua_pushcclosure(lua_State* l, lua_CFunction fn, int n);
void lua_pushboolean(lua_State* l, int b);
void lua_pushlightuserdata(lua_State* l, void* p);
void lua_pushglobaltable(lua_State* l);
inline void lua_pushcfunction(lua_State* l, lua_CFunction f)
{
    lua_pushcclosure(l, f, 0);
}

// ---- get / set
int lua_getglobal(lua_State* l, const char* name);
int lua_gettable(lua_State* l, int idx);
int lua_getfield(lua_State* l, int idx, const char* k);
int lua_geti(lua_State* l, int idx, lua_Integer n);
int lua_rawget(lua_State* l, int idx);
int lua_rawgeti(lua_State* l, int idx, lua_Integer n);
void lua_createtable(lua_State* l, int narr, int nrec);
void* lua_newuserdatauv(lua_State* l, size_t size, int nuvalue);
int lua_getmetatable(lua_State* l, int objindex);
void lua_setglobal(lua_State* l, const char* name);
void lua_settable(lua_State* l, int idx);
void lua_setfield(lua_State* l, int idx, const char* k);
void lua_seti(lua_State* l, int idx, lua_Integer n);
void lua_rawset(lua_State* l, int idx);
void lua_rawseti(lua_State* l, int idx, lua_Integer n);
int lua_setmetatable(lua_State* l, int objindex);
const char* lua_setupvalue(lua_State* l, int funcindex, int n);
inline void lua_newtable(lua_State* l)
{
    lua_createtable(l, 0, 0);
}

// ---- calls, errors, misc
void lua_call(lua_State* l, int nargs, int nresults);
int lua_pcall(lua_State* l, int nargs, int nresults, int msgh);
int lua_error(lua_State* l);
int lua_next(lua_State* l, int idx);
void lua_concat(lua_State* l, int n);
void lua_len(lua_State* l, int idx);
size_t lua_stringtonumber(lua_State* l, const char* s);
int lua_getstack(lua_State* l, int level, lua_Debug* ar);
int lua_getinfo(lua_State* l, const char* what, lua_Debug* ar);

// ---- auxiliary library
int luaL_newmetatable(lua_State* l, const char* tname);
void luaL_setmetatable(lua_State* l, const char* tname);
void* luaL_testudata(lua_State* l, int ud, const char* tname);
void* luaL_checkudata(lua_State* l, int ud, const char* tname);
int luaL_getmetafield(lua_State* l, int obj, const char* e);
int luaL_callmeta(lua_State* l, int obj, const char* e);
const char* luaL_tolstring(lua_State* l, int idx, size_t* len);
int luaL_argerror(lua_State* l, int arg, const char* extramsg);
int luaL_typeerror(lua_State* l, int arg, const char* tname);
const char* luaL_checklstring(lua_State* l, int arg, size_t* len);
const char* luaL_optlstring(lua_State* l, int arg, const char* def, size_t* len);
lua_Number luaL_checknumber(lua_State* l, int arg);
lua_Number luaL_optnumber(lua_State* l, int arg, lua_Number def);
lua_Integer luaL_checkinteger(lua_State* l, int arg);
lua_Integer luaL_optinteger(lua_State* l, int arg, lua_Integer def);
void luaL_checkstack(lua_State* l, int sz, const char* msg);
void luaL_checktype(lua_State* l, int arg, int t);
void luaL_checkany(lua_State* l, int arg);
void luaL_where(lua_State* l, int lvl);
int luaL_error(lua_State* l, const char* fmt, ...);
lua_Integer luaL_len(lua_State* l, int idx);
void luaL_setfuncs(lua_State* l, const luaL_Reg* regs, int nup);
void luaL_requiref(lua_State* l, const char* modname, lua_CFunction openf, int glb);
int luaL_loadbuffer(lua_State* l, const char* buff, size_t sz, const char* name);
void luaL_traceback(lua_State* l, lua_State* l1, const char* msg, int level);
inline const char* luaL_checkstring(lua_State* l, int arg)
{
    return luaL_checklstring(l, arg, nullptr);
}
inline const char* luaL_optstring(lua_State* l, int arg, const char* def)
{
    return luaL_optlstring(l, arg, def, nullptr);
}
inline const char* luaL_typename(lua_State* l, int idx)
{
    return lua_typename(l, lua_type(l, idx));
}
inline int luaL_getmetatable(lua_State* l, const char* tname)
{
    return lua_getfield(l, LUA_REGISTRYINDEX, tname);
}

// ---- the standard libraries jkl has (base, table, string, math)
int luaopen_base(lua_State* l);
int luaopen_table(lua_State* l);
int luaopen_string(lua_State* l);
int luaopen_math(lua_State* l);

// NOLINTEND(readability-identifier-naming)
