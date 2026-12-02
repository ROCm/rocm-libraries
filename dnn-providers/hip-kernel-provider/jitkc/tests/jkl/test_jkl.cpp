// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jitkc_test_jkl: unit tests of the jkl interpreter through its embedding API, for the properties the semantic
// cases (tests/jkl/cases, compared with Lua's output) cannot show: memory accounting and its cap, a close that
// frees every object (cycles included), the step budget, the recursion and nesting limits, deterministic table
// iteration, independent states on several threads, and recovery after errors.
#include "jkl/lua_api.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace
{

int gFailures = 0;

void check(bool ok, const std::string& what)
{
    if(!ok)
    {
        std::printf("FAIL %s\n", what.c_str());
        ++gFailures;
    }
}

struct Memory
{
    size_t used = 0;
    size_t cap = size_t(256) << 20;
    size_t peak = 0;
    bool hit = false;
};

void* countingAlloc(void* ud, void* ptr, size_t osize, size_t nsize)
{
    auto* m = static_cast<Memory*>(ud);
    const size_t old = ptr != nullptr ? osize : 0;
    if(nsize == 0)
    {
        std::free(ptr);
        m->used -= old;
        return nullptr;
    }
    if(nsize > old && m->used - old + nsize > m->cap)
    {
        m->hit = true;
        return nullptr;
    }
    void* p = std::realloc(ptr, nsize);
    if(p != nullptr)
    {
        m->used = m->used - old + nsize;
        m->peak = std::max(m->peak, m->used);
    }
    return p;
}

// Captured print output.
std::string& out(lua_State* l)
{
    lua_getfield(l, LUA_REGISTRYINDEX, "test.out");
    auto* s = static_cast<std::string*>(lua_touserdata(l, -1));
    lua_pop(l, 1);
    return *s;
}

int print(lua_State* l)
{
    const int n = lua_gettop(l);
    for(int i = 1; i <= n; ++i)
    {
        out(l) += (i > 1 ? "\t" : "") + std::string(luaL_tolstring(l, i, nullptr));
        lua_pop(l, 1);
    }
    out(l) += "\n";
    return 0;
}

struct Run
{
    int status = LUA_OK;
    std::string out;
    std::string err;
};

int gSteps = 0;
int gStepLimit = 0;
void stepHook(lua_State* l, lua_Debug* /*ar*/)
{
    ++gSteps;
    if(gStepLimit > 0 && gSteps > gStepLimit)
    {
        luaL_error(l, "step budget");
    }
}

Run run(const std::string& code, Memory* mem = nullptr, int hookEvery = 0)
{
    Memory local;
    Memory* m = mem != nullptr ? mem : &local;
    lua_State* l = lua_newstate(countingAlloc, m);
    std::string captured;
    lua_pushlightuserdata(l, &captured);
    lua_setfield(l, LUA_REGISTRYINDEX, "test.out");
    luaL_requiref(l, LUA_GNAME, luaopen_base, 1);
    luaL_requiref(l, LUA_TABLIBNAME, luaopen_table, 1);
    luaL_requiref(l, LUA_STRLIBNAME, luaopen_string, 1);
    luaL_requiref(l, LUA_MATHLIBNAME, luaopen_math, 1);
    lua_pop(l, 4);
    lua_pushcfunction(l, print);
    lua_setglobal(l, "print");
    if(hookEvery > 0)
    {
        lua_sethook(l, stepHook, LUA_MASKCOUNT, hookEvery);
    }
    Run r;
    r.status = luaL_loadbuffer(l, code.data(), code.size(), "@t.lua");
    if(r.status == LUA_OK)
    {
        r.status = lua_pcall(l, 0, 0, 0);
    }
    if(r.status != LUA_OK)
    {
        r.err = lua_tostring(l, -1) != nullptr ? lua_tostring(l, -1) : "?";
    }
    lua_close(l);
    r.out = captured;
    return r;
}

void testCloseFreesEverything()
{
    Memory m;
    const Run r = run("local t = {} t.self = t\n"
                      "local mt = {} mt.__index = mt setmetatable(mt, mt)\n"
                      "local f f = function() return f end\n"
                      "local a, b = {}, {} a.b = b b.a = a\n"
                      "local s = ('x'):rep(1000)\n"
                      "print(#s)",
                      &m);
    check(r.status == LUA_OK && r.out == "1000\n", "close: run (" + r.err + ")");
    check(m.used == 0, "close: " + std::to_string(m.used) + " bytes left after lua_close");
    check(m.peak > 1000, "close: allocations go through the allocator");
}

void testMemoryCap()
{
    Memory m;
    m.cap = size_t(4) << 20;
    const Run r = run("local t = {} for i = 1, 1e9 do t[i] = {i} end", &m);
    check(r.status == LUA_ERRMEM && m.hit, "memory cap: status " + std::to_string(r.status));
    check(m.used == 0, "memory cap: memory returned after the error");
    Memory m2;
    m2.cap = size_t(4) << 20;
    const Run r2 = run("local s = string.rep('x', 1 << 30)", &m2);
    check(r2.status == LUA_ERRMEM && m2.hit, "memory cap: string.rep is checked before it builds");
}

void testStepBudget()
{
    gSteps = 0;
    gStepLimit = 1000;
    const Run r = run("while true do end", nullptr, 100);
    check(r.status == LUA_ERRRUN && r.err == "step budget",
          "steps: endless loop stopped (" + r.err + ")");
    // the count is deterministic and does not count reads of locals and constants
    gStepLimit = 0;
    gSteps = 0;
    run("local s = 0 for i = 1, 1000 do s = s + i end", nullptr, 1);
    const int first = gSteps;
    gSteps = 0;
    run("local s = 0 for i = 1, 1000 do s = s + i end", nullptr, 1);
    check(first == gSteps && first > 1000 && first < 5000,
          "steps: deterministic and about one per operation (" + std::to_string(first) + ")");
}

void testRecursionAndNesting()
{
    const Run r = run("local function f() return 1 + f() end f()");
    check(r.status == LUA_ERRRUN && r.err.find("stack overflow") != std::string::npos,
          "recursion: '" + r.err + "'");
    // tail calls reuse the frame: a million of them need no stack
    const Run t = run("local function f(n) if n == 0 then return 'done' end return f(n - 1) end "
                      "print(f(1000000))");
    check(t.status == LUA_OK && t.out == "done\n", "tail calls: " + t.err);
    // a __index function calling itself: the host-call limit
    const Run c = run(
        "local t = setmetatable({}, {__index = function(t, k) return t[k] end}) local _ = t.x");
    check(c.status == LUA_ERRRUN && c.err.find("C stack overflow") != std::string::npos,
          "host calls: " + c.err);
    const std::string deep = "local x = " + std::string(300, '(') + "1" + std::string(300, ')');
    const Run d = run(deep);
    check(d.status != LUA_OK && d.err.find("C stack overflow") != std::string::npos,
          "nesting: " + d.err);
}

void testDeterministicIteration()
{
    const Run r = run("local t = {}\n"
                      "for _, k in ipairs({'zeta', 'alpha', 'mid', 'beta'}) do t[k] = #k end\n"
                      "t.mid = nil t.omega = 5 t.mid = 3\n"
                      "local ks = {} for k in pairs(t) do ks[#ks + 1] = k end\n"
                      "print(table.concat(ks, ' '))");
    // the order keys were added; a key removed and added again may move to the end (here: a rehash in between)
    check(r.out == "zeta alpha beta omega mid\n", "pairs order: '" + r.out + "'");
}

void testThreads()
{
    const std::string code = "local t = {} for i = 1, 2000 do t[i] = tostring(i * 3) end\n"
                             "table.sort(t) print(t[1], t[2000], #table.concat(t))";
    const std::string want = run(code).out;
    std::vector<std::string> got(4);
    std::vector<std::thread> ts;
    ts.reserve(got.size());
    for(std::string& g : got)
    {
        ts.emplace_back([&code, &g] { g = run(code).out; });
    }
    for(std::thread& t : ts)
    {
        t.join();
    }
    for(const std::string& g : got)
    {
        check(g == want, "threads: independent states agree");
    }
}

void testErrorRecovery()
{
    Memory m;
    lua_State* l = lua_newstate(countingAlloc, &m);
    luaL_requiref(l, LUA_GNAME, luaopen_base, 1);
    lua_pop(l, 1);
    const int top = lua_gettop(l);
    for(int i = 0; i < 100; ++i)
    {
        const std::string code
            = "local t = {} for i = 1, 10 do t[i] = {} end error('e" + std::to_string(i) + "')";
        luaL_loadbuffer(l, code.data(), code.size(), "@e.lua");
        const int st = lua_pcall(l, 0, 0, 0);
        check(st == LUA_ERRRUN && lua_gettop(l) == top + 1, "recovery: one error value left");
        lua_pop(l, 1);
    }
    check(lua_gettop(l) == top, "recovery: stack restored");
    lua_close(l);
    check(m.used == 0, "recovery: nothing leaked");
}

void testNames()
{
    // A host function reachable under several names: a traceback names the first one registered (Lua picks one
    // at random, by its seeded string hash).
    const Run r = run("string.alias = string.rep local s = string.alias()");
    check(r.err.find("bad argument #1 to 'alias'") != std::string::npos, "names: " + r.err);
}

void testLengthOfHoles()
{
    // # of a table that is not a sequence: Lua returns any border; jkl the end of its array part.
    const Run r = run(
        "local w = {} w[1] = 1 w[2] = 2 w[4] = 4 print(#w, #{1, nil, 3}, #{nil, nil}, #{n = 1})");
    check(r.out == "2\t3\t0\t0\n", "length of holes: '" + r.out + "'");
}

} // namespace

int main()
{
    testCloseFreesEverything();
    testMemoryCap();
    testStepBudget();
    testRecursionAndNesting();
    testDeterministicIteration();
    testThreads();
    testErrorRecovery();
    testNames();
    testLengthOfHoles();
    std::printf("%s (%d failures)\n", gFailures == 0 ? "PASS" : "FAIL", gFailures);
    return gFailures == 0 ? 0 : 1;
}
