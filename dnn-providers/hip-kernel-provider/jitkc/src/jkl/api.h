// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The jkl embedding API: the stack-based host interface front/jkl_front.cpp uses (and the jkl libraries are
// written in), with the names and the behavior of the Lua 5.4 C API functions it covers, so the jitkc front
// end builds unchanged against either implementation. Only what jitkc uses is here.
//
// Stack indices: 1.. from the bottom of the running function's frame, -1.. from the top, JKL_REGISTRYINDEX for
// the registry. Errors (jkl_error, jklL_error, a failing operation) unwind to the innermost jkl_pcall as C++
// exceptions, so C++ locals in host functions are destroyed.
#pragma once

#include <cstdarg>
#include <cstddef>
#include <cstdint>

namespace jitkc::jkl
{
class State;
} // namespace jitkc::jkl

// NOLINTBEGIN(readability-identifier-naming): the names are the API's, so jkl_front.cpp builds against either.

using jkl_State = jitkc::jkl::State;
using jkl_Integer = int64_t;
using jkl_Unsigned = uint64_t;
using jkl_Number = double;
using jkl_CFunction = int (*)(jkl_State*);
using jkl_Alloc = void* (*)(void* ud, void* ptr, size_t osize, size_t nsize);

constexpr int JKL_OK = 0;
constexpr int JKL_YIELD = 1;
constexpr int JKL_ERRRUN = 2;
constexpr int JKL_ERRSYNTAX = 3;
constexpr int JKL_ERRMEM = 4;
constexpr int JKL_ERRERR = 5;

constexpr int JKL_TNONE = -1;
constexpr int JKL_TNIL = 0;
constexpr int JKL_TBOOLEAN = 1;
constexpr int JKL_TLIGHTUSERDATA = 2;
constexpr int JKL_TNUMBER = 3;
constexpr int JKL_TSTRING = 4;
constexpr int JKL_TTABLE = 5;
constexpr int JKL_TFUNCTION = 6;
constexpr int JKL_TUSERDATA = 7;

constexpr int JKL_MULTRET = -1;
constexpr int JKL_REGISTRYINDEX = -1001000;
constexpr int JKL_RIDX_GLOBALS = 2;
constexpr int JKL_MINSTACK = 20;

constexpr int JKL_OPADD = 0;
constexpr int JKL_OPSUB = 1;
constexpr int JKL_OPMUL = 2;
constexpr int JKL_OPMOD = 3;
constexpr int JKL_OPPOW = 4;
constexpr int JKL_OPDIV = 5;
constexpr int JKL_OPIDIV = 6;
constexpr int JKL_OPBAND = 7;
constexpr int JKL_OPBOR = 8;
constexpr int JKL_OPBXOR = 9;
constexpr int JKL_OPSHL = 10;
constexpr int JKL_OPSHR = 11;
constexpr int JKL_OPUNM = 12;
constexpr int JKL_OPBNOT = 13;
constexpr int JKL_OPEQ = 0;
constexpr int JKL_OPLT = 1;
constexpr int JKL_OPLE = 2;

constexpr int JKL_HOOKCOUNT = 3;
constexpr int JKL_MASKCOUNT = 1 << JKL_HOOKCOUNT;

constexpr const char* JKL_GNAME = "_G";
constexpr const char* JKL_LOADED_TABLE = "_LOADED";
constexpr const char* JKL_TABLIBNAME = "table";
constexpr const char* JKL_STRLIBNAME = "string";
constexpr const char* JKL_MATHLIBNAME = "math";
constexpr int JKL_IDSIZE = 60;

struct jkl_Debug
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
    char short_src[JKL_IDSIZE] = {};
    size_t i_ci = 0; // the frame (private)
};
using jkl_Hook = void (*)(jkl_State*, jkl_Debug*);

struct jklL_Reg
{
    const char* name;
    jkl_CFunction func;
};

// ---- state
jkl_State* jkl_newstate(jkl_Alloc f, void* ud);
void jkl_close(jkl_State* l);
jkl_Alloc jkl_getallocf(jkl_State* l, void** ud);
void jkl_sethook(jkl_State* l, jkl_Hook f, int eventMask, int instructions);
// Counts one operation toward the count hook; host-library loops call it once per element.
void jkl_step(jkl_State* l);

// ---- stack
int jkl_absindex(jkl_State* l, int idx);
int jkl_gettop(jkl_State* l);
void jkl_settop(jkl_State* l, int idx);
void jkl_pushvalue(jkl_State* l, int idx);
void jkl_rotate(jkl_State* l, int idx, int n);
void jkl_copy(jkl_State* l, int from, int to);
int jkl_checkstack(jkl_State* l, int n);
void jkl_insert(jkl_State* l, int idx);
void jkl_remove(jkl_State* l, int idx);
void jkl_replace(jkl_State* l, int idx);
inline void jkl_pop(jkl_State* l, int n)
{
    jkl_settop(l, -n - 1);
}

// ---- access
int jkl_type(jkl_State* l, int idx);
const char* jkl_typename(jkl_State* l, int tp);
int jkl_isnumber(jkl_State* l, int idx);
int jkl_isstring(jkl_State* l, int idx);
int jkl_isinteger(jkl_State* l, int idx);
int jkl_iscfunction(jkl_State* l, int idx);
jkl_Number jkl_tonumberx(jkl_State* l, int idx, int* isnum);
jkl_Integer jkl_tointegerx(jkl_State* l, int idx, int* isnum);
int jkl_toboolean(jkl_State* l, int idx);
const char* jkl_tolstring(jkl_State* l, int idx, size_t* len);
jkl_Unsigned jkl_rawlen(jkl_State* l, int idx);
void* jkl_touserdata(jkl_State* l, int idx);
const void* jkl_topointer(jkl_State* l, int idx);
int jkl_rawequal(jkl_State* l, int a, int b);
int jkl_compare(jkl_State* l, int a, int b, int op);
void jkl_arith(jkl_State* l, int op);
inline jkl_Number jkl_tonumber(jkl_State* l, int idx)
{
    return jkl_tonumberx(l, idx, nullptr);
}
inline jkl_Integer jkl_tointeger(jkl_State* l, int idx)
{
    return jkl_tointegerx(l, idx, nullptr);
}
inline const char* jkl_tostring(jkl_State* l, int idx)
{
    return jkl_tolstring(l, idx, nullptr);
}
inline bool jkl_isfunction(jkl_State* l, int idx)
{
    return jkl_type(l, idx) == JKL_TFUNCTION;
}
inline bool jkl_istable(jkl_State* l, int idx)
{
    return jkl_type(l, idx) == JKL_TTABLE;
}
inline bool jkl_isnil(jkl_State* l, int idx)
{
    return jkl_type(l, idx) == JKL_TNIL;
}
inline bool jkl_isboolean(jkl_State* l, int idx)
{
    return jkl_type(l, idx) == JKL_TBOOLEAN;
}
inline bool jkl_isnone(jkl_State* l, int idx)
{
    return jkl_type(l, idx) == JKL_TNONE;
}
inline bool jkl_isnoneornil(jkl_State* l, int idx)
{
    return jkl_type(l, idx) <= 0;
}

// ---- push
void jkl_pushnil(jkl_State* l);
void jkl_pushnumber(jkl_State* l, jkl_Number n);
void jkl_pushinteger(jkl_State* l, jkl_Integer n);
const char* jkl_pushlstring(jkl_State* l, const char* s, size_t len);
const char* jkl_pushstring(jkl_State* l, const char* s);
const char* jkl_pushvfstring(jkl_State* l, const char* fmt, va_list argp);
const char* jkl_pushfstring(jkl_State* l, const char* fmt, ...);
void jkl_pushcclosure(jkl_State* l, jkl_CFunction fn, int n);
void jkl_pushboolean(jkl_State* l, int b);
void jkl_pushlightuserdata(jkl_State* l, void* p);
void jkl_pushglobaltable(jkl_State* l);
inline void jkl_pushcfunction(jkl_State* l, jkl_CFunction f)
{
    jkl_pushcclosure(l, f, 0);
}

// ---- get / set
int jkl_getglobal(jkl_State* l, const char* name);
int jkl_gettable(jkl_State* l, int idx);
int jkl_getfield(jkl_State* l, int idx, const char* k);
int jkl_geti(jkl_State* l, int idx, jkl_Integer n);
int jkl_rawget(jkl_State* l, int idx);
int jkl_rawgeti(jkl_State* l, int idx, jkl_Integer n);
void jkl_createtable(jkl_State* l, int narr, int nrec);
void* jkl_newuserdatauv(jkl_State* l, size_t size, int nuvalue);
int jkl_getmetatable(jkl_State* l, int objindex);
void jkl_setglobal(jkl_State* l, const char* name);
void jkl_settable(jkl_State* l, int idx);
void jkl_setfield(jkl_State* l, int idx, const char* k);
void jkl_seti(jkl_State* l, int idx, jkl_Integer n);
void jkl_rawset(jkl_State* l, int idx);
void jkl_rawseti(jkl_State* l, int idx, jkl_Integer n);
int jkl_setmetatable(jkl_State* l, int objindex);
const char* jkl_setupvalue(jkl_State* l, int funcindex, int n);
inline void jkl_newtable(jkl_State* l)
{
    jkl_createtable(l, 0, 0);
}

// ---- calls, errors, misc
void jkl_call(jkl_State* l, int nargs, int nresults);
int jkl_pcall(jkl_State* l, int nargs, int nresults, int msgh);
int jkl_error(jkl_State* l);
int jkl_next(jkl_State* l, int idx);
void jkl_concat(jkl_State* l, int n);
void jkl_len(jkl_State* l, int idx);
size_t jkl_stringtonumber(jkl_State* l, const char* s);
int jkl_getstack(jkl_State* l, int level, jkl_Debug* ar);
int jkl_getinfo(jkl_State* l, const char* what, jkl_Debug* ar);

// ---- auxiliary library
int jklL_newmetatable(jkl_State* l, const char* tname);
void jklL_setmetatable(jkl_State* l, const char* tname);
void* jklL_testudata(jkl_State* l, int ud, const char* tname);
void* jklL_checkudata(jkl_State* l, int ud, const char* tname);
int jklL_getmetafield(jkl_State* l, int obj, const char* e);
int jklL_callmeta(jkl_State* l, int obj, const char* e);
const char* jklL_tolstring(jkl_State* l, int idx, size_t* len);
int jklL_argerror(jkl_State* l, int arg, const char* extramsg);
int jklL_typeerror(jkl_State* l, int arg, const char* tname);
const char* jklL_checklstring(jkl_State* l, int arg, size_t* len);
const char* jklL_optlstring(jkl_State* l, int arg, const char* def, size_t* len);
jkl_Number jklL_checknumber(jkl_State* l, int arg);
jkl_Number jklL_optnumber(jkl_State* l, int arg, jkl_Number def);
jkl_Integer jklL_checkinteger(jkl_State* l, int arg);
jkl_Integer jklL_optinteger(jkl_State* l, int arg, jkl_Integer def);
void jklL_checkstack(jkl_State* l, int sz, const char* msg);
void jklL_checktype(jkl_State* l, int arg, int t);
void jklL_checkany(jkl_State* l, int arg);
void jklL_where(jkl_State* l, int lvl);
int jklL_error(jkl_State* l, const char* fmt, ...);
jkl_Integer jklL_len(jkl_State* l, int idx);
void jklL_setfuncs(jkl_State* l, const jklL_Reg* regs, int nup);
void jklL_requiref(jkl_State* l, const char* modname, jkl_CFunction openf, int glb);
int jklL_loadbuffer(jkl_State* l, const char* buff, size_t sz, const char* name);
void jklL_traceback(jkl_State* l, jkl_State* l1, const char* msg, int level);
inline const char* jklL_checkstring(jkl_State* l, int arg)
{
    return jklL_checklstring(l, arg, nullptr);
}
inline const char* jklL_optstring(jkl_State* l, int arg, const char* def)
{
    return jklL_optlstring(l, arg, def, nullptr);
}
inline const char* jklL_typename(jkl_State* l, int idx)
{
    return jkl_typename(l, jkl_type(l, idx));
}
inline int jklL_getmetatable(jkl_State* l, const char* tname)
{
    return jkl_getfield(l, JKL_REGISTRYINDEX, tname);
}

// ---- the standard libraries jkl has (base, table, string, math)
int jklopen_base(jkl_State* l);
int jklopen_table(jkl_State* l);
int jklopen_string(jkl_State* l);
int jklopen_math(jkl_State* l);

// NOLINTEND(readability-identifier-naming)
