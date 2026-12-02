// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jkl_mock_front: runs a kernel file's code the way front/lua_front.cpp does (the same sandbox, module loading,
// location chains, print, traceback and budgets), with recording stand-ins for the IR builder: every jitkc.*
// call, device-value operator and method prints one trace line with its arguments and source location. It
// builds against jkl's embedding API, or (JKL_MOCK_ORACLE) against the vendored Lua 5.4.7, and
// tests/jkl/differential.py compares the two traces on every kernel source and std module in the tree.
//
//   jkl_mock_front <kernel.jitkc | code.lua> --std DIR [--root DIR]... [--param NAME]... [--knob K=V]...
//                  [--fact K=V]... [--chunk NAME]
#if JKL_MOCK_ORACLE
#include <lauxlib.h>
#include <lua.h>
#include <lualib.h>
#else
#include "jkl/lua_api.h"
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace
{

const char* const VALUE_MT = "mock.Value";

struct Gen
{
    std::string kernelChunk;
    std::vector<std::string> importing;
    std::vector<std::string> roots; // module roots: std dir first
    int nextId = 0;
    int ops = 0;
    std::string out;
};

Gen* gen(lua_State* l)
{
    lua_getfield(l, LUA_REGISTRYINDEX, "jitkc.gen");
    auto* g = static_cast<Gen*>(lua_touserdata(l, -1));
    lua_pop(l, 1);
    return g;
}

std::string kernelLocation(lua_State* l)
{
    lua_Debug ar;
    std::string inner;
    for(int level = 0; lua_getstack(l, level, &ar) != 0; ++level)
    {
        if(lua_getinfo(l, "Sl", &ar) == 0)
        {
            break;
        }
        if(ar.currentline <= 0 || ar.source == nullptr || ar.source[0] != '@')
        {
            continue;
        }
        std::string here = std::string(ar.short_src) + ":" + std::to_string(ar.currentline);
        const bool isKernel = ar.short_src == gen(l)->kernelChunk;
        if(inner.empty())
        {
            if(isKernel)
            {
                return here;
            }
            inner = here;
        }
        else if(isKernel)
        {
            here += " via ";
            here += inner;
            return here;
        }
    }
    return inner;
}

int pushValue(lua_State* l)
{
    auto* id = static_cast<int*>(lua_newuserdatauv(l, sizeof(int), 0));
    *id = gen(l)->nextId++;
    luaL_setmetatable(l, VALUE_MT);
    return *id;
}

std::string describe(lua_State* l, int i)
{
    switch(lua_type(l, i))
    {
    case LUA_TNONE:
        return "none";
    case LUA_TNIL:
        return "nil";
    case LUA_TBOOLEAN:
        return lua_toboolean(l, i) != 0 ? "true" : "false";
    case LUA_TNUMBER:
    {
        std::array<char, 64> buf{};
        if(lua_isinteger(l, i) != 0)
        {
            std::snprintf(
                buf.data(), buf.size(), "%lld", static_cast<long long>(lua_tointeger(l, i)));
        }
        else
        {
            std::snprintf(buf.data(), buf.size(), "%.17g", lua_tonumber(l, i));
        }
        return buf.data();
    }
    case LUA_TSTRING:
    {
        size_t n = 0;
        const char* s = lua_tolstring(l, i, &n);
        return "\"" + std::string(s, n) + "\"";
    }
    case LUA_TTABLE:
    {
        std::string s = "{";
        const int t = lua_absindex(l, i);
        const auto n = static_cast<lua_Integer>(lua_rawlen(l, t));
        for(lua_Integer k = 1; k <= n && k <= 8; ++k)
        {
            lua_rawgeti(l, t, k);
            s += (k > 1 ? "," : "") + describe(l, -1);
            lua_pop(l, 1);
        }
        return s + "}";
    }
    case LUA_TFUNCTION:
        return "fn";
    case LUA_TUSERDATA:
    {
        void* p = luaL_testudata(l, i, VALUE_MT);
        return p != nullptr ? "%" + std::to_string(*static_cast<int*>(p)) : "ud";
    }
    default:
        return "?";
    }
}

void record(lua_State* l, const std::string& what, int first, int last)
{
    std::string s = what + "(";
    for(int i = first; i <= last; ++i)
    {
        s += (i > first ? ", " : "") + describe(l, i);
    }
    s += ") @" + kernelLocation(l);
    gen(l)->out += s + "\n";
    // the builder's op cap (ir.h): a runaway unrolled loop stops at the same op in both implementations
    if(++gen(l)->ops > 262144)
    {
        luaL_error(l, "kernel too large: more than 262144 BIR ops");
    }
}

// ---- device values

template <size_t Idx>
int binop(lua_State* l);
const std::array<const char*, 12> BINOPS
    = {"add", "sub", "mul", "div", "mod", "idiv", "band", "bor", "bxor", "shl", "shr", "unm"};
template <size_t Idx>
int binop(lua_State* l)
{
    record(l, BINOPS[Idx], 1, 2);
    const int id = pushValue(l);
    gen(l)->out += "  -> %" + std::to_string(id) + "\n";
    return 1;
}

int eqMeta(lua_State* l)
{
    return luaL_error(l,
                      "'==' / '~=' on device values compares Lua object identity: use a:eq(b) / "
                      "a:ne(b) (or jitkc.eq / jitkc.ne) for device comparisons");
}
int ltMeta(lua_State* l)
{
    return luaL_error(l,
                      "'<' / '>' on device values: use a:lt(b) / a:gt(b) (or jitkc.lt / jitkc.gt) "
                      "for device comparisons");
}
int leMeta(lua_State* l)
{
    return luaL_error(l,
                      "'<=' / '>=' on device values: use a:le(b) / a:ge(b) (or jitkc.le / "
                      "jitkc.ge) for device comparisons");
}

const std::array<const char*, 22> METHODS = {
    "type", "cast", "ucast", "bitcast", "trunc", "at", "gep", "load", "store", "extract", "insert",
    "lt",   "le",   "gt",    "ge",      "eq",    "ne", "ult", "ule",  "ugt",   "uge",     "get"};
template <size_t Idx>
int method(lua_State* l)
{
    if(luaL_testudata(l, 1, VALUE_MT) == nullptr)
    {
        return luaL_error(
            l, "%s: expected a device value, got %s", METHODS[Idx], luaL_typename(l, 1));
    }
    record(l, std::string(":") + METHODS[Idx], 1, lua_gettop(l));
    if(std::strcmp(METHODS[Idx], "type") == 0)
    {
        lua_pushstring(l, "i32");
        return 1;
    }
    if(std::strcmp(METHODS[Idx], "store") == 0)
    {
        return 0;
    }
    pushValue(l);
    return 1;
}
template <size_t... Idx>
void registerMethods(lua_State* l, std::index_sequence<Idx...> /*indices*/)
{
    ((lua_pushcfunction(l, method<Idx>), lua_setfield(l, -2, METHODS[Idx])), ...);
}

int valueIndex(lua_State* l)
{
    if(lua_type(l, 2) == LUA_TSTRING)
    {
        luaL_getmetatable(l, VALUE_MT);
        lua_getfield(l, -1, "methods");
        lua_getfield(l, -1, lua_tostring(l, 2));
        if(lua_isnil(l, -1))
        {
            return luaL_error(l, "device value has no method '%s'", lua_tostring(l, 2));
        }
        return 1;
    }
    record(l, "load", 1, 2);
    pushValue(l);
    return 1;
}
int valueNewindex(lua_State* l)
{
    record(l, "store", 1, 3);
    return 0;
}
int valueTostring(lua_State* l)
{
    lua_pushfstring(l, "<%%%d : %s>", *static_cast<int*>(luaL_checkudata(l, 1, VALUE_MT)), "i32");
    return 1;
}

// ---- jitkc.*

int bodyCall(lua_State* l, int fn, int nargs)
{
    luaL_checkstack(l, 2, "mock: body call");
    const int top = lua_gettop(l) - nargs;
    lua_pushvalue(l, fn);
    lua_insert(l, top + 1);
    lua_call(l, nargs, LUA_MULTRET);
    return lua_gettop(l) - top;
}

int bFor(lua_State* l)
{
    record(l, "for_", 1, lua_gettop(l));
    const int body = lua_istable(l, 4) ? 5 : 4;
    luaL_checktype(l, body, LUA_TFUNCTION);
    int ncarried = 0;
    if(body == 5)
    {
        ncarried = static_cast<int>(luaL_len(l, 4));
    }
    luaL_checkstack(l, ncarried + 2, "mock: carried values");
    pushValue(l);
    for(int i = 0; i < ncarried; ++i)
    {
        pushValue(l);
    }
    const int n = bodyCall(l, body, 1 + ncarried);
    lua_pop(l, n);
    for(int i = 0; i < ncarried; ++i)
    {
        pushValue(l);
    }
    return ncarried;
}

int bIf(lua_State* l)
{
    record(l, "if_", 1, 1);
    luaL_checktype(l, 2, LUA_TFUNCTION);
    const bool hasElse = !lua_isnoneornil(l, 3);
    lua_settop(l, 3);
    lua_Debug ar;
    lua_pushvalue(l, 2);
    lua_getinfo(l, ">S", &ar);
    gen(l)->out += "  then body " + std::string(ar.short_src) + ":" + std::to_string(ar.linedefined)
                   + "-" + std::to_string(ar.lastlinedefined) + "\n";
    const int nt = bodyCall(l, 2, 0);
    lua_pop(l, nt);
    int ne = 0;
    if(hasElse)
    {
        ne = bodyCall(l, 3, 0);
        lua_pop(l, ne);
    }
    luaL_checkstack(l, nt + 1, "mock: if results");
    for(int i = 0; i < nt; ++i)
    {
        pushValue(l);
    }
    return nt;
}

int bSimpleBody(lua_State* l, int fnIdx, const char* name)
{
    record(l, name, 1, lua_gettop(l));
    luaL_checktype(l, fnIdx, LUA_TFUNCTION);
    lua_settop(l, fnIdx);
    const int n = bodyCall(l, fnIdx, 0);
    return n;
}
int bRepeat(lua_State* l)
{
    bSimpleBody(l, 1, "repeat_until");
    return 0;
}
int bAlias(lua_State* l)
{
    return bSimpleBody(l, 2, "alias");
}

int bFunc(lua_State* l)
{
    record(l, "func", 1, 1);
    luaL_checktype(l, 1, LUA_TTABLE);
    lua_getfield(l, 1, "params");
    const int np = lua_istable(l, -1) ? static_cast<int>(luaL_len(l, -1)) : 0;
    lua_pop(l, 1);
    lua_getfield(l, 1, "body");
    luaL_checktype(l, -1, LUA_TFUNCTION);
    const int body = lua_gettop(l);
    luaL_checkstack(l, np + 2, "mock: func params");
    for(int i = 0; i < np; ++i)
    {
        pushValue(l);
    }
    const int n = bodyCall(l, body, np);
    lua_pop(l, n);
    pushValue(l);
    return 1;
}

int bRequire(lua_State* l)
{
    if(lua_toboolean(l, 1) == 0)
    {
        return luaL_error(l, "unsupported: %s", luaL_optstring(l, 2, "requirement failed"));
    }
    return 0;
}

int bHas(lua_State* l)
{
    record(l, "has", 1, 1);
    lua_pushboolean(l, 1);
    return 1;
}

int bLlvmVersion(lua_State* l)
{
    lua_pushinteger(l, 24);
    lua_pushinteger(l, 0);
    lua_pushinteger(l, 0);
    return 3;
}

int bHooks(lua_State* l)
{
    lua_newtable(l);
    return 1;
}

int bEpilogue(lua_State* l)
{
    record(l, "epilogue", 1, 2);
    pushValue(l);
    lua_newtable(l);
    return 2;
}

std::string readFile(const std::string& p)
{
    const std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

int bImport(lua_State* l)
{
    std::string name = luaL_checkstring(l, 1);
    if(name == "std")
    {
        name = "std.version";
    }
    Gen* g = gen(l);
    lua_getfield(l, LUA_REGISTRYINDEX, "jitkc.modules");
    const int cache = lua_gettop(l);
    if(lua_getfield(l, cache, name.c_str()) == LUA_TTABLE)
    {
        return 1;
    }
    lua_pop(l, 1);
    for(const std::string& n : g->importing)
    {
        if(n == name)
        {
            std::string chain;
            for(const std::string& m : g->importing)
            {
                chain += m + " -> ";
            }
            return luaL_error(l, "jitkc.import: import cycle: %s%s", chain.c_str(), name.c_str());
        }
    }
    // std.a.b -> <std>/a/b.lua; x.y -> <root>/x/y.lua
    std::string rel = name;
    const bool isStd = rel.starts_with("std.");
    if(isStd)
    {
        rel = rel.substr(4);
    }
    for(char& c : rel)
    {
        if(c == '.')
        {
            c = '/';
        }
    }
    rel += ".lua";
    std::string text;
    std::string chunkName;
    for(size_t r = 0; r < g->roots.size(); ++r)
    {
        if((r == 0) != isStd)
        {
            continue;
        }
        const std::ifstream f(g->roots[r] + "/" + rel);
        if(f.good())
        {
            text = readFile(g->roots[r] + "/" + rel);
            chunkName = (isStd ? "std/" : "") + rel;
            break;
        }
    }
    if(chunkName.empty())
    {
        return luaL_error(l, "jitkc.import: module '%s' not found", name.c_str());
    }
    const std::string chunk = "@" + chunkName;
    if(luaL_loadbuffer(l, text.data(), text.size(), chunk.c_str()) != LUA_OK)
    {
        return luaL_error(l, "jitkc.import: %s", lua_tostring(l, -1));
    }
    lua_newtable(l);
    lua_newtable(l);
    lua_getfield(l, LUA_REGISTRYINDEX, "jitkc.modbase");
    lua_setfield(l, -2, "__index");
    lua_setmetatable(l, -2);
    lua_setupvalue(l, -2, 1);
    g->importing.push_back(name);
    lua_call(l, 0, 1);
    g->importing.pop_back();
    if(!lua_istable(l, -1))
    {
        return luaL_error(l,
                          "jitkc.import: module '%s' (%s) must return a table, got %s",
                          name.c_str(),
                          chunkName.c_str(),
                          luaL_typename(l, -1));
    }
    lua_pushvalue(l, -1);
    lua_setfield(l, cache, name.c_str());
    return 1;
}

// Generic builder calls: record, return one new device value.
const std::array<const char*, 66> GENERIC = {"const",       "thread_id",
                                             "block_id",    "block_size",
                                             "global_id",   "sqrt",
                                             "rsqrt",       "exp",
                                             "exp2",        "log",
                                             "log2",        "abs",
                                             "floor",       "ceil",
                                             "min",         "max",
                                             "fma",         "select",
                                             "cast",        "bitcast",
                                             "splat",       "vec",
                                             "barrier",     "ret",
                                             "lds",         "atomic_add",
                                             "atomic",      "atomic_cas",
                                             "fence",       "wait",
                                             "asm",         "param_facts",
                                             "umin",        "umax",
                                             "shuffle",     "concat",
                                             "fcmp",        "alias_domain",
                                             "alias_scope", "intrinsic",
                                             "var",         "fn_attr",
                                             "buffer",      "autovectorize",
                                             "block_order", "flat_workgroup_min",
                                             "ir_flags",    "call",
                                             "opaque",      "fast_math",
                                             "symbol",      "llvm_option",
                                             "prologue",    "and_",
                                             "or_",         "not_",
                                             "lt",          "le",
                                             "gt",          "ge",
                                             "eq",          "ne",
                                             "udiv",        "urem",
                                             "ushr",        "note"};
template <size_t Idx>
int generic(lua_State* l)
{
    record(l, GENERIC[Idx], 1, lua_gettop(l));
    pushValue(l);
    return 1;
}
template <size_t... Idx>
void registerGeneric(lua_State* l, std::index_sequence<Idx...> /*indices*/)
{
    ((lua_pushcfunction(l, generic<Idx>), lua_setfield(l, -2, GENERIC[Idx])), ...);
}

int lPrint(lua_State* l)
{
    std::string line = "[" + kernelLocation(l) + "]";
    const int n = lua_gettop(l);
    for(int i = 1; i <= n; ++i)
    {
        line += i == 1 ? " " : "\t";
        size_t len = 0;
        const char* s = luaL_tolstring(l, i, &len);
        std::string t(s, len);
        if(t.find(": 0x") != std::string::npos)
        {
            t = t.substr(0, t.find(": 0x")) + ": ADDR"; // addresses differ between runs
        }
        line += t;
        lua_pop(l, 1);
    }
    gen(l)->out += line + "\n";
    return 0;
}

int lNoPatterns(lua_State* l)
{
    return luaL_error(
        l, "string pattern functions (find, match, gmatch, gsub) are not available in kernel code");
}

int traceback(lua_State* l)
{
    const char* msg = lua_type(l, 1) == LUA_TSTRING || lua_type(l, 1) == LUA_TNUMBER
                          ? lua_tostring(l, 1)
                          : nullptr;
    const std::string fallback
        = std::string("error object is a ") + luaL_typename(l, 1) + " value, not a message";
    luaL_traceback(l, l, msg != nullptr ? msg : fallback.c_str(), 1);
    return 1;
}

constexpr size_t MEMORY_CAP = size_t(256) << 20;
constexpr long long STEP_CAP = 50'000'000;
constexpr int HOOK_EVERY = 1000;
struct Budget
{
    size_t used = 0;
    long long steps = 0;
    bool memoryHit = false;
};
void* budgetAlloc(void* ud, void* ptr, size_t osize, size_t nsize)
{
    auto* b = static_cast<Budget*>(ud);
    const size_t old = ptr != nullptr ? osize : 0;
    if(nsize == 0)
    {
        std::free(ptr);
        b->used -= old;
        return nullptr;
    }
    if(nsize > old && b->used - old + nsize > MEMORY_CAP)
    {
        b->memoryHit = true;
        return nullptr;
    }
    void* p = std::realloc(ptr, nsize);
    if(p != nullptr)
    {
        b->used = b->used - old + nsize;
    }
    return p;
}
void budgetHook(lua_State* l, lua_Debug* /*ar*/)
{
    void* ud = nullptr;
    lua_getallocf(l, &ud);
    auto* b = static_cast<Budget*>(ud);
    b->steps += HOOK_EVERY;
    if(b->steps > STEP_CAP)
    {
        luaL_error(
            l,
            "compile-time budget exceeded: kernel code ran more than %d million Lua instructions",
            50);
    }
}

} // namespace

int main(int argc, char** argv)
{
    std::string file;
    std::vector<std::pair<std::string, std::string>> facts;
    std::string chunkName;
    std::vector<std::string> params;
    std::vector<std::pair<std::string, std::string>> knobs;
    Gen g;
    std::string stdDir;
    std::vector<std::string> roots;
    for(int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        const auto next = [&] { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if(a == "--std")
        {
            stdDir = next();
        }
        else if(a == "--root")
        {
            roots.push_back(next());
        }
        else if(a == "--param")
        {
            params.push_back(next());
        }
        else if(a == "--knob")
        {
            const std::string kv = next();
            knobs.emplace_back(kv.substr(0, kv.find('=')), kv.substr(kv.find('=') + 1));
        }
        else if(a == "--fact")
        {
            const std::string kv = next();
            facts.emplace_back(kv.substr(0, kv.find('=')), kv.substr(kv.find('=') + 1));
        }
        else if(a == "--chunk")
        {
            chunkName = next();
        }
        else
        {
            file = a;
        }
    }
    g.roots.push_back(stdDir);
    g.roots.insert(g.roots.end(), roots.begin(), roots.end());
    const std::string text = readFile(file);
    std::string code = text;
    int firstLine = 1;
    if(file.size() > 6 && file.substr(file.size() - 6) == ".jitkc")
    {
        // the code section: after a line "code:", indented
        size_t pos = 0;
        int line = 1;
        while(pos < text.size())
        {
            const size_t e = text.find('\n', pos);
            const std::string ln
                = text.substr(pos, e == std::string::npos ? std::string::npos : e - pos);
            if(ln.starts_with("code:"))
            {
                code = e == std::string::npos ? "" : text.substr(e + 1);
                firstLine = line + 1;
                break;
            }
            pos = e == std::string::npos ? text.size() : e + 1;
            ++line;
        }
    }
    if(chunkName.empty())
    {
        chunkName = file.substr(file.find_last_of('/') + 1);
    }
    g.kernelChunk = chunkName;

    Budget budget;
    lua_State* l = lua_newstate(budgetAlloc, &budget);
    lua_sethook(l, budgetHook, LUA_MASKCOUNT, HOOK_EVERY);
    luaL_requiref(l, LUA_GNAME, luaopen_base, 1);
    luaL_requiref(l, LUA_TABLIBNAME, luaopen_table, 1);
    luaL_requiref(l, LUA_STRLIBNAME, luaopen_string, 1);
    luaL_requiref(l, LUA_MATHLIBNAME, luaopen_math, 1);
    lua_pop(l, 4);
    for(const char* n : {"dofile",
                         "loadfile",
                         "load",
                         "require",
                         "collectgarbage",
                         "pcall",
                         "xpcall",
                         "warn",
                         "_VERSION"})
    {
        lua_pushnil(l);
        lua_setglobal(l, n);
    }
    lua_getglobal(l, "string");
    for(const char* f : {"find", "match", "gmatch", "gsub"})
    {
        lua_pushcfunction(l, lNoPatterns);
        lua_setfield(l, -2, f);
    }
    for(const char* f : {"pack", "packsize", "unpack", "dump"})
    {
        lua_pushnil(l);
        lua_setfield(l, -2, f);
    }
    lua_pop(l, 1);
    lua_getglobal(l, "math");
    lua_pushnil(l);
    lua_setfield(l, -2, "random");
    lua_pushnil(l);
    lua_setfield(l, -2, "randomseed");
    lua_pop(l, 1);
    lua_pushcfunction(l, lPrint);
    lua_setglobal(l, "print");
    lua_pushlightuserdata(l, &g);
    lua_setfield(l, LUA_REGISTRYINDEX, "jitkc.gen");

    luaL_newmetatable(l, VALUE_MT);
    const std::array<std::pair<const char*, lua_CFunction>, 18> meta
        = {{{"__add", binop<0>},
            {"__sub", binop<1>},
            {"__mul", binop<2>},
            {"__div", binop<3>},
            {"__mod", binop<4>},
            {"__idiv", binop<5>},
            {"__band", binop<6>},
            {"__bor", binop<7>},
            {"__bxor", binop<8>},
            {"__shl", binop<9>},
            {"__shr", binop<10>},
            {"__unm", binop<11>},
            {"__eq", eqMeta},
            {"__lt", ltMeta},
            {"__le", leMeta},
            {"__index", valueIndex},
            {"__newindex", valueNewindex},
            {"__tostring", valueTostring}}};
    for(const auto& [n, f] : meta)
    {
        lua_pushcfunction(l, f);
        lua_setfield(l, -2, n);
    }
    lua_newtable(l);
    registerMethods(l, std::make_index_sequence<METHODS.size()>{});
    lua_pushcfunction(l, method<21>);
    lua_setfield(l, -2, "set");
    lua_setfield(l, -2, "methods");
    lua_pop(l, 1);

    lua_newtable(l);
    registerGeneric(l, std::make_index_sequence<GENERIC.size()>{});
    const std::array<std::pair<const char*, lua_CFunction>, 12> special
        = {{{"for_", bFor},
            {"if_", bIf},
            {"repeat_until", bRepeat},
            {"alias", bAlias},
            {"func", bFunc},
            {"require", bRequire},
            {"has", bHas},
            {"llvm_version", bLlvmVersion},
            {"hooks", bHooks},
            {"epilogue", bEpilogue},
            {"import", bImport},
            {"uniform", generic<0>}}};
    for(const auto& [n, f] : special)
    {
        lua_pushcfunction(l, f);
        lua_setfield(l, -2, n);
    }
    lua_setglobal(l, "jitkc");

    for(const std::string& p : params)
    {
        pushValue(l);
        lua_setglobal(l, p.c_str());
    }
    lua_newtable(l);
    for(const auto& [k, v] : knobs)
    {
        char* end = nullptr;
        const long long iv = std::strtoll(v.c_str(), &end, 10);
        if(!v.empty() && *end == '\0')
        {
            lua_pushinteger(l, iv);
        }
        else if(v == "true" || v == "false")
        {
            lua_pushboolean(l, v == "true" ? 1 : 0);
        }
        else
        {
            lua_pushstring(l, v.c_str());
        }
        lua_setfield(l, -2, k.c_str());
    }
    lua_setglobal(l, "knob");
    lua_newtable(l);
    for(const auto& [k, v] : facts)
    {
        char* end = nullptr;
        const long long iv = std::strtoll(v.c_str(), &end, 0);
        if(!v.empty() && *end == '\0')
        {
            lua_pushinteger(l, iv);
        }
        else if(v == "true" || v == "false")
        {
            lua_pushboolean(l, v == "true" ? 1 : 0);
        }
        else
        {
            lua_pushstring(l, v.c_str());
        }
        lua_setfield(l, -2, k.c_str());
    }
    lua_setglobal(l, "target");

    lua_newtable(l);
    lua_setfield(l, LUA_REGISTRYINDEX, "jitkc.modules");
    lua_newtable(l);
    lua_pushglobaltable(l);
    lua_pushnil(l);
    while(lua_next(l, -2) != 0)
    {
        bool skip = lua_type(l, -2) == LUA_TSTRING
                    && (std::string(lua_tostring(l, -2)) == "knob"
                        || std::string(lua_tostring(l, -2)) == "_G");
        for(const std::string& p : params)
        {
            skip = skip || (lua_type(l, -2) == LUA_TSTRING && p == lua_tostring(l, -2));
        }
        if(skip)
        {
            lua_pop(l, 1);
        }
        else
        {
            lua_pushvalue(l, -2);
            lua_insert(l, -2);
            lua_settable(l, -5);
        }
    }
    lua_pop(l, 1);
    lua_setfield(l, LUA_REGISTRYINDEX, "jitkc.modbase");

    std::string padded(static_cast<size_t>(std::max(0, firstLine - 1)), '\n');
    padded += code;
    const std::string chunk = "@" + chunkName;
    lua_pushcfunction(l, traceback);
    const auto errText = [&] {
        if(budget.memoryHit)
        {
            return std::string("compile-time memory budget exceeded");
        }
        const char* m = lua_type(l, -1) == LUA_TSTRING || lua_type(l, -1) == LUA_TNUMBER
                            ? lua_tostring(l, -1)
                            : nullptr;
        return std::string(m != nullptr ? m : "error object is not a string");
    };
    std::string err;
    if(luaL_loadbuffer(l, padded.data(), padded.size(), chunk.c_str()) != LUA_OK)
    {
        err = "lua: " + errText();
    }
    else if(lua_pcall(l, 0, 0, -2) != LUA_OK)
    {
        err = "kernel code: " + errText();
    }
    lua_close(l);
    std::string out = g.out + (err.empty() ? "OK\n" : "ERROR " + err + "\n");
    // addresses differ between runs and implementations
    for(size_t p = out.find(": 0x"); p != std::string::npos; p = out.find(": 0x", p + 1))
    {
        size_t e = p + 4;
        while(e < out.size() && std::isxdigit(static_cast<unsigned char>(out[e])) != 0)
        {
            ++e;
        }
        out.replace(p + 2, e - p - 2, "ADDR");
    }
    std::fwrite(out.data(), 1, out.size(), stdout);
    return 0;
}
