// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jkl_mock_front: runs a kernel file's code the way front/jkl_front.cpp does (the same sandbox, module loading,
// location chains, print, traceback and budgets), with recording stand-ins for the IR builder: every jitkc.*
// call, device-value operator and method prints one trace line with its arguments and source location.
// tests/jkl/differential.py compares its output with recorded outputs, or the outputs of two builds (before and
// after an interpreter change) on every kernel source and std module in the tree.
//
//   jkl_mock_front <kernel.jitkc | code.lua> --std DIR [--root DIR]... [--param NAME]... [--knob K=V]...
//                  [--fact K=V]... [--chunk NAME]
#include "jkl/api.h"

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

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#endif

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

Gen* gen(jkl_State* l)
{
    jkl_getfield(l, JKL_REGISTRYINDEX, "jitkc.gen");
    auto* g = static_cast<Gen*>(jkl_touserdata(l, -1));
    jkl_pop(l, 1);
    return g;
}

std::string kernelLocation(jkl_State* l)
{
    jkl_Debug ar;
    std::string inner;
    for(int level = 0; jkl_getstack(l, level, &ar) != 0; ++level)
    {
        if(jkl_getinfo(l, "Sl", &ar) == 0)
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

int pushValue(jkl_State* l)
{
    auto* id = static_cast<int*>(jkl_newuserdatauv(l, sizeof(int), 0));
    *id = gen(l)->nextId++;
    jklL_setmetatable(l, VALUE_MT);
    return *id;
}

std::string describe(jkl_State* l, int i)
{
    switch(jkl_type(l, i))
    {
    case JKL_TNONE:
        return "none";
    case JKL_TNIL:
        return "nil";
    case JKL_TBOOLEAN:
        return jkl_toboolean(l, i) != 0 ? "true" : "false";
    case JKL_TNUMBER:
    {
        std::array<char, 64> buf{};
        if(jkl_isinteger(l, i) != 0)
        {
            std::snprintf(
                buf.data(), buf.size(), "%lld", static_cast<long long>(jkl_tointeger(l, i)));
        }
        else
        {
            std::snprintf(buf.data(), buf.size(), "%.17g", jkl_tonumber(l, i));
        }
        return buf.data();
    }
    case JKL_TSTRING:
    {
        size_t n = 0;
        const char* s = jkl_tolstring(l, i, &n);
        return "\"" + std::string(s, n) + "\"";
    }
    case JKL_TTABLE:
    {
        std::string s = "{";
        const int t = jkl_absindex(l, i);
        const auto n = static_cast<jkl_Integer>(jkl_rawlen(l, t));
        for(jkl_Integer k = 1; k <= n && k <= 8; ++k)
        {
            jkl_rawgeti(l, t, k);
            s += (k > 1 ? "," : "") + describe(l, -1);
            jkl_pop(l, 1);
        }
        return s + "}";
    }
    case JKL_TFUNCTION:
        return "fn";
    case JKL_TUSERDATA:
    {
        void* p = jklL_testudata(l, i, VALUE_MT);
        return p != nullptr ? "%" + std::to_string(*static_cast<int*>(p)) : "ud";
    }
    default:
        return "?";
    }
}

void record(jkl_State* l, const std::string& what, int first, int last)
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
        jklL_error(l, "kernel too large: more than 262144 BIR ops");
    }
}

// ---- device values

template <size_t Idx>
int binop(jkl_State* l);
const std::array<const char*, 12> BINOPS
    = {"add", "sub", "mul", "div", "mod", "idiv", "band", "bor", "bxor", "shl", "shr", "unm"};
template <size_t Idx>
int binop(jkl_State* l)
{
    record(l, BINOPS[Idx], 1, 2);
    const int id = pushValue(l);
    gen(l)->out += "  -> %" + std::to_string(id) + "\n";
    return 1;
}

int eqMeta(jkl_State* l)
{
    return jklL_error(l,
                      "'==' / '~=' on device values compares object identity: use a:eq(b) / "
                      "a:ne(b) (or jitkc.eq / jitkc.ne) for device comparisons");
}
int ltMeta(jkl_State* l)
{
    return jklL_error(l,
                      "'<' / '>' on device values: use a:lt(b) / a:gt(b) (or jitkc.lt / jitkc.gt) "
                      "for device comparisons");
}
int leMeta(jkl_State* l)
{
    return jklL_error(l,
                      "'<=' / '>=' on device values: use a:le(b) / a:ge(b) (or jitkc.le / "
                      "jitkc.ge) for device comparisons");
}

const std::array<const char*, 22> METHODS = {
    "type", "cast", "ucast", "bitcast", "trunc", "at", "gep", "load", "store", "extract", "insert",
    "lt",   "le",   "gt",    "ge",      "eq",    "ne", "ult", "ule",  "ugt",   "uge",     "get"};
template <size_t Idx>
int method(jkl_State* l)
{
    if(jklL_testudata(l, 1, VALUE_MT) == nullptr)
    {
        return jklL_error(
            l, "%s: expected a device value, got %s", METHODS[Idx], jklL_typename(l, 1));
    }
    record(l, std::string(":") + METHODS[Idx], 1, jkl_gettop(l));
    if(std::strcmp(METHODS[Idx], "type") == 0)
    {
        jkl_pushstring(l, "i32");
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
void registerMethods(jkl_State* l, std::index_sequence<Idx...> /*indices*/)
{
    ((jkl_pushcfunction(l, method<Idx>), jkl_setfield(l, -2, METHODS[Idx])), ...);
}

int valueIndex(jkl_State* l)
{
    if(jkl_type(l, 2) == JKL_TSTRING)
    {
        jklL_getmetatable(l, VALUE_MT);
        jkl_getfield(l, -1, "methods");
        jkl_getfield(l, -1, jkl_tostring(l, 2));
        if(jkl_isnil(l, -1))
        {
            return jklL_error(l, "device value has no method '%s'", jkl_tostring(l, 2));
        }
        return 1;
    }
    record(l, "load", 1, 2);
    pushValue(l);
    return 1;
}
int valueNewindex(jkl_State* l)
{
    record(l, "store", 1, 3);
    return 0;
}
int valueTostring(jkl_State* l)
{
    jkl_pushfstring(l, "<%%%d : %s>", *static_cast<int*>(jklL_checkudata(l, 1, VALUE_MT)), "i32");
    return 1;
}

// ---- jitkc.*

int bodyCall(jkl_State* l, int fn, int nargs)
{
    jklL_checkstack(l, 2, "mock: body call");
    const int top = jkl_gettop(l) - nargs;
    jkl_pushvalue(l, fn);
    jkl_insert(l, top + 1);
    jkl_call(l, nargs, JKL_MULTRET);
    return jkl_gettop(l) - top;
}

int bFor(jkl_State* l)
{
    record(l, "for_", 1, jkl_gettop(l));
    const int body = jkl_istable(l, 4) ? 5 : 4;
    jklL_checktype(l, body, JKL_TFUNCTION);
    int ncarried = 0;
    if(body == 5)
    {
        ncarried = static_cast<int>(jklL_len(l, 4));
    }
    jklL_checkstack(l, ncarried + 2, "mock: carried values");
    pushValue(l);
    for(int i = 0; i < ncarried; ++i)
    {
        pushValue(l);
    }
    const int n = bodyCall(l, body, 1 + ncarried);
    jkl_pop(l, n);
    for(int i = 0; i < ncarried; ++i)
    {
        pushValue(l);
    }
    return ncarried;
}

int bIf(jkl_State* l)
{
    record(l, "if_", 1, 1);
    jklL_checktype(l, 2, JKL_TFUNCTION);
    const bool hasElse = !jkl_isnoneornil(l, 3);
    jkl_settop(l, 3);
    jkl_Debug ar;
    jkl_pushvalue(l, 2);
    jkl_getinfo(l, ">S", &ar);
    gen(l)->out += "  then body " + std::string(ar.short_src) + ":" + std::to_string(ar.linedefined)
                   + "-" + std::to_string(ar.lastlinedefined) + "\n";
    const int nt = bodyCall(l, 2, 0);
    jkl_pop(l, nt);
    int ne = 0;
    if(hasElse)
    {
        ne = bodyCall(l, 3, 0);
        jkl_pop(l, ne);
    }
    jklL_checkstack(l, nt + 1, "mock: if results");
    for(int i = 0; i < nt; ++i)
    {
        pushValue(l);
    }
    return nt;
}

// jitkc.while_([inits,] cond, body): the condition and the body each run once, with one value per init.
int bWhile(jkl_State* l)
{
    record(l, "while_", 1, jkl_gettop(l));
    const int cond = jkl_istable(l, 1) ? 2 : 1;
    jklL_checktype(l, cond, JKL_TFUNCTION);
    jklL_checktype(l, cond + 1, JKL_TFUNCTION);
    const int ncarried = cond == 2 ? static_cast<int>(jklL_len(l, 1)) : 0;
    jkl_settop(l, cond + 1);
    for(int fn = cond; fn <= cond + 1; ++fn)
    {
        jklL_checkstack(l, ncarried + 2, "mock: carried values");
        for(int i = 0; i < ncarried; ++i)
        {
            pushValue(l);
        }
        const int n = bodyCall(l, fn, ncarried);
        jkl_pop(l, n);
    }
    jklL_checkstack(l, ncarried + 1, "mock: while results");
    for(int i = 0; i < ncarried; ++i)
    {
        pushValue(l);
    }
    return ncarried;
}

int bSimpleBody(jkl_State* l, int fnIdx, const char* name)
{
    record(l, name, 1, jkl_gettop(l));
    jklL_checktype(l, fnIdx, JKL_TFUNCTION);
    jkl_settop(l, fnIdx);
    const int n = bodyCall(l, fnIdx, 0);
    return n;
}
int bRepeat(jkl_State* l)
{
    bSimpleBody(l, 1, "repeat_until");
    return 0;
}
int bAlias(jkl_State* l)
{
    return bSimpleBody(l, 2, "alias");
}

int bFunc(jkl_State* l)
{
    record(l, "func", 1, 1);
    jklL_checktype(l, 1, JKL_TTABLE);
    jkl_getfield(l, 1, "params");
    const int np = jkl_istable(l, -1) ? static_cast<int>(jklL_len(l, -1)) : 0;
    jkl_pop(l, 1);
    jkl_getfield(l, 1, "body");
    jklL_checktype(l, -1, JKL_TFUNCTION);
    const int body = jkl_gettop(l);
    jklL_checkstack(l, np + 2, "mock: func params");
    for(int i = 0; i < np; ++i)
    {
        pushValue(l);
    }
    const int n = bodyCall(l, body, np);
    jkl_pop(l, n);
    pushValue(l);
    return 1;
}

int bRequire(jkl_State* l)
{
    if(jkl_toboolean(l, 1) == 0)
    {
        return jklL_error(l, "unsupported: %s", jklL_optstring(l, 2, "requirement failed"));
    }
    return 0;
}

int bHas(jkl_State* l)
{
    record(l, "has", 1, 1);
    jkl_pushboolean(l, 1);
    return 1;
}

int bLlvmVersion(jkl_State* l)
{
    jkl_pushinteger(l, 24);
    jkl_pushinteger(l, 0);
    jkl_pushinteger(l, 0);
    return 3;
}

int bHooks(jkl_State* l)
{
    jkl_newtable(l);
    return 1;
}

int bEpilogue(jkl_State* l)
{
    record(l, "epilogue", 1, 2);
    pushValue(l);
    jkl_newtable(l);
    return 2;
}

std::string readFile(const std::string& p)
{
    const std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

int bImport(jkl_State* l)
{
    std::string name = jklL_checkstring(l, 1);
    if(name == "std")
    {
        name = "std.version";
    }
    Gen* g = gen(l);
    jkl_getfield(l, JKL_REGISTRYINDEX, "jitkc.modules");
    const int cache = jkl_gettop(l);
    if(jkl_getfield(l, cache, name.c_str()) == JKL_TTABLE)
    {
        return 1;
    }
    jkl_pop(l, 1);
    for(const std::string& n : g->importing)
    {
        if(n == name)
        {
            std::string chain;
            for(const std::string& m : g->importing)
            {
                chain += m + " -> ";
            }
            return jklL_error(l, "jitkc.import: import cycle: %s%s", chain.c_str(), name.c_str());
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
        return jklL_error(l, "jitkc.import: module '%s' not found", name.c_str());
    }
    const std::string chunk = "@" + chunkName;
    if(jklL_loadbuffer(l, text.data(), text.size(), chunk.c_str()) != JKL_OK)
    {
        return jklL_error(l, "jitkc.import: %s", jkl_tostring(l, -1));
    }
    jkl_newtable(l);
    jkl_newtable(l);
    jkl_getfield(l, JKL_REGISTRYINDEX, "jitkc.modbase");
    jkl_setfield(l, -2, "__index");
    jkl_setmetatable(l, -2);
    jkl_setupvalue(l, -2, 1);
    g->importing.push_back(name);
    jkl_call(l, 0, 1);
    g->importing.pop_back();
    if(!jkl_istable(l, -1))
    {
        return jklL_error(l,
                          "jitkc.import: module '%s' (%s) must return a table, got %s",
                          name.c_str(),
                          chunkName.c_str(),
                          jklL_typename(l, -1));
    }
    jkl_pushvalue(l, -1);
    jkl_setfield(l, cache, name.c_str());
    return 1;
}

// Generic builder calls: record, return one new device value.
const std::array<const char*, 68> GENERIC = {"const",       "thread_id",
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
                                             "ushr",        "note",
                                             "break_",      "continue_"};
template <size_t Idx>
int generic(jkl_State* l)
{
    record(l, GENERIC[Idx], 1, jkl_gettop(l));
    pushValue(l);
    return 1;
}
template <size_t... Idx>
void registerGeneric(jkl_State* l, std::index_sequence<Idx...> /*indices*/)
{
    ((jkl_pushcfunction(l, generic<Idx>), jkl_setfield(l, -2, GENERIC[Idx])), ...);
}

int lPrint(jkl_State* l)
{
    std::string line = "[" + kernelLocation(l) + "]";
    const int n = jkl_gettop(l);
    for(int i = 1; i <= n; ++i)
    {
        line += i == 1 ? " " : "\t";
        size_t len = 0;
        const char* s = jklL_tolstring(l, i, &len);
        std::string t(s, len);
        if(t.find(": 0x") != std::string::npos)
        {
            t = t.substr(0, t.find(": 0x")) + ": ADDR"; // addresses differ between runs
        }
        line += t;
        jkl_pop(l, 1);
    }
    gen(l)->out += line + "\n";
    return 0;
}

int lNoPatterns(jkl_State* l)
{
    return jklL_error(
        l, "string pattern functions (find, match, gmatch, gsub) are not available in kernel code");
}

int traceback(jkl_State* l)
{
    const char* msg = jkl_type(l, 1) == JKL_TSTRING || jkl_type(l, 1) == JKL_TNUMBER
                          ? jkl_tostring(l, 1)
                          : nullptr;
    const std::string fallback
        = std::string("error object is a ") + jklL_typename(l, 1) + " value, not a message";
    jklL_traceback(l, l, msg != nullptr ? msg : fallback.c_str(), 1);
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
void budgetHook(jkl_State* l, jkl_Debug* /*ar*/)
{
    void* ud = nullptr;
    jkl_getallocf(l, &ud);
    auto* b = static_cast<Budget*>(ud);
    b->steps += HOOK_EVERY;
    if(b->steps > STEP_CAP)
    {
        jklL_error(
            l, "compile-time budget exceeded: kernel code ran more than %d million operations", 50);
    }
}

} // namespace

int main(int argc, char** argv)
{
#if defined(_WIN32)
    // The trace is compared byte for byte with recorded LF output: no CRLF translation.
    _setmode(_fileno(stdout), _O_BINARY);
#endif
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
        chunkName = file.substr(file.find_last_of("/\\") + 1);
    }
    g.kernelChunk = chunkName;

    Budget budget;
    jkl_State* l = jkl_newstate(budgetAlloc, &budget);
    jkl_sethook(l, budgetHook, JKL_MASKCOUNT, HOOK_EVERY);
    jklL_requiref(l, JKL_GNAME, jklopen_base, 1);
    jklL_requiref(l, JKL_TABLIBNAME, jklopen_table, 1);
    jklL_requiref(l, JKL_STRLIBNAME, jklopen_string, 1);
    jklL_requiref(l, JKL_MATHLIBNAME, jklopen_math, 1);
    jkl_pop(l, 4);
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
        jkl_pushnil(l);
        jkl_setglobal(l, n);
    }
    jkl_getglobal(l, "string");
    for(const char* f : {"find", "match", "gmatch", "gsub"})
    {
        jkl_pushcfunction(l, lNoPatterns);
        jkl_setfield(l, -2, f);
    }
    for(const char* f : {"pack", "packsize", "unpack", "dump"})
    {
        jkl_pushnil(l);
        jkl_setfield(l, -2, f);
    }
    jkl_pop(l, 1);
    jkl_getglobal(l, "math");
    jkl_pushnil(l);
    jkl_setfield(l, -2, "random");
    jkl_pushnil(l);
    jkl_setfield(l, -2, "randomseed");
    jkl_pop(l, 1);
    jkl_pushcfunction(l, lPrint);
    jkl_setglobal(l, "print");
    jkl_pushlightuserdata(l, &g);
    jkl_setfield(l, JKL_REGISTRYINDEX, "jitkc.gen");

    jklL_newmetatable(l, VALUE_MT);
    const std::array<std::pair<const char*, jkl_CFunction>, 18> meta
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
        jkl_pushcfunction(l, f);
        jkl_setfield(l, -2, n);
    }
    jkl_newtable(l);
    registerMethods(l, std::make_index_sequence<METHODS.size()>{});
    jkl_pushcfunction(l, method<21>);
    jkl_setfield(l, -2, "set");
    jkl_setfield(l, -2, "methods");
    jkl_pop(l, 1);

    jkl_newtable(l);
    registerGeneric(l, std::make_index_sequence<GENERIC.size()>{});
    const std::array<std::pair<const char*, jkl_CFunction>, 13> special
        = {{{"for_", bFor},
            {"while_", bWhile},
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
        jkl_pushcfunction(l, f);
        jkl_setfield(l, -2, n);
    }
    jkl_setglobal(l, "jitkc");

    for(const std::string& p : params)
    {
        pushValue(l);
        jkl_setglobal(l, p.c_str());
    }
    jkl_newtable(l);
    for(const auto& [k, v] : knobs)
    {
        char* end = nullptr;
        const long long iv = std::strtoll(v.c_str(), &end, 10);
        if(!v.empty() && *end == '\0')
        {
            jkl_pushinteger(l, iv);
        }
        else if(v == "true" || v == "false")
        {
            jkl_pushboolean(l, v == "true" ? 1 : 0);
        }
        else
        {
            jkl_pushstring(l, v.c_str());
        }
        jkl_setfield(l, -2, k.c_str());
    }
    jkl_setglobal(l, "knob");
    jkl_newtable(l);
    for(const auto& [k, v] : facts)
    {
        char* end = nullptr;
        const long long iv = std::strtoll(v.c_str(), &end, 0);
        if(!v.empty() && *end == '\0')
        {
            jkl_pushinteger(l, iv);
        }
        else if(v == "true" || v == "false")
        {
            jkl_pushboolean(l, v == "true" ? 1 : 0);
        }
        else
        {
            jkl_pushstring(l, v.c_str());
        }
        jkl_setfield(l, -2, k.c_str());
    }
    jkl_setglobal(l, "target");

    jkl_newtable(l);
    jkl_setfield(l, JKL_REGISTRYINDEX, "jitkc.modules");
    jkl_newtable(l);
    jkl_pushglobaltable(l);
    jkl_pushnil(l);
    while(jkl_next(l, -2) != 0)
    {
        bool skip = jkl_type(l, -2) == JKL_TSTRING
                    && (std::string(jkl_tostring(l, -2)) == "knob"
                        || std::string(jkl_tostring(l, -2)) == "_G");
        for(const std::string& p : params)
        {
            skip = skip || (jkl_type(l, -2) == JKL_TSTRING && p == jkl_tostring(l, -2));
        }
        if(skip)
        {
            jkl_pop(l, 1);
        }
        else
        {
            jkl_pushvalue(l, -2);
            jkl_insert(l, -2);
            jkl_settable(l, -5);
        }
    }
    jkl_pop(l, 1);
    jkl_setfield(l, JKL_REGISTRYINDEX, "jitkc.modbase");

    std::string padded(static_cast<size_t>(std::max(0, firstLine - 1)), '\n');
    padded += code;
    const std::string chunk = "@" + chunkName;
    jkl_pushcfunction(l, traceback);
    const auto errText = [&] {
        if(budget.memoryHit)
        {
            return std::string("compile-time memory budget exceeded");
        }
        const char* m = jkl_type(l, -1) == JKL_TSTRING || jkl_type(l, -1) == JKL_TNUMBER
                            ? jkl_tostring(l, -1)
                            : nullptr;
        return std::string(m != nullptr ? m : "error object is not a string");
    };
    std::string err;
    if(jklL_loadbuffer(l, padded.data(), padded.size(), chunk.c_str()) != JKL_OK)
    {
        err = "jkl: " + errText();
    }
    else if(jkl_pcall(l, 0, 0, -2) != JKL_OK)
    {
        err = "kernel code: " + errText();
    }
    jkl_close(l);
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
