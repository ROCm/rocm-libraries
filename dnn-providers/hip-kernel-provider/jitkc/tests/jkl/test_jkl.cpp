// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jitkc_test_jkl: unit tests of the jkl interpreter through its embedding API, for the properties the semantic
// cases (tests/jkl/cases, compared with Lua's output) cannot show: memory accounting and its cap, a close that
// frees every object (cycles included), the step budget, the recursion and nesting limits, deterministic table
// iteration, independent states on several threads, and recovery after errors.
#include "jkl/api.h"
#include "worker/process.h"

#include <cstdint>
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
std::string& out(jkl_State* l)
{
    jkl_getfield(l, JKL_REGISTRYINDEX, "test.out");
    auto* s = static_cast<std::string*>(jkl_touserdata(l, -1));
    jkl_pop(l, 1);
    return *s;
}

int print(jkl_State* l)
{
    const int n = jkl_gettop(l);
    for(int i = 1; i <= n; ++i)
    {
        out(l) += (i > 1 ? "\t" : "") + std::string(jklL_tolstring(l, i, nullptr));
        jkl_pop(l, 1);
    }
    out(l) += '\n';
    return 0;
}

struct Run
{
    int status = JKL_OK;
    std::string out;
    std::string err;
};

int gSteps = 0;
int gStepLimit = 0;
void stepHook(jkl_State* l, jkl_Debug* /*ar*/)
{
    ++gSteps;
    if(gStepLimit > 0 && gSteps > gStepLimit)
    {
        jklL_error(l, "step budget");
    }
}

Run run(const std::string& code, Memory* mem = nullptr, int hookEvery = 0)
{
    Memory local;
    Memory* m = mem != nullptr ? mem : &local;
    jkl_State* l = jkl_newstate(countingAlloc, m);
    std::string captured;
    jkl_pushlightuserdata(l, &captured);
    jkl_setfield(l, JKL_REGISTRYINDEX, "test.out");
    jklL_requiref(l, JKL_GNAME, jklopen_base, 1);
    jklL_requiref(l, JKL_TABLIBNAME, jklopen_table, 1);
    jklL_requiref(l, JKL_STRLIBNAME, jklopen_string, 1);
    jklL_requiref(l, JKL_MATHLIBNAME, jklopen_math, 1);
    jkl_pop(l, 4);
    jkl_pushcfunction(l, print);
    jkl_setglobal(l, "print");
    if(hookEvery > 0)
    {
        jkl_sethook(l, stepHook, JKL_MASKCOUNT, hookEvery);
    }
    Run r;
    r.status = jklL_loadbuffer(l, code.data(), code.size(), "@t.lua");
    if(r.status == JKL_OK)
    {
        r.status = jkl_pcall(l, 0, 0, 0);
    }
    if(r.status != JKL_OK)
    {
        r.err = jkl_tostring(l, -1) != nullptr ? jkl_tostring(l, -1) : "?";
    }
    jkl_close(l);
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
    check(r.status == JKL_OK && r.out == "1000\n", "close: run (" + r.err + ")");
    check(m.used == 0, "close: " + std::to_string(m.used) + " bytes left after jkl_close");
    check(m.peak > 1000, "close: allocations go through the allocator");
}

void testMemoryCap()
{
    Memory m;
    m.cap = size_t(4) << 20;
    const Run r = run("local t = {} for i = 1, 1e9 do t[i] = {i} end", &m);
    check(r.status == JKL_ERRMEM && m.hit, "memory cap: status " + std::to_string(r.status));
    check(m.used == 0, "memory cap: memory returned after the error");
    Memory m2;
    m2.cap = size_t(4) << 20;
    const Run r2 = run("local s = string.rep('x', 1 << 30)", &m2);
    check(r2.status == JKL_ERRMEM && m2.hit, "memory cap: string.rep is checked before it builds");
}

void testStepBudget()
{
    gSteps = 0;
    gStepLimit = 1000;
    const Run r = run("while true do end", nullptr, 100);
    check(r.status == JKL_ERRRUN && r.err == "step budget",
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
    check(r.status == JKL_ERRRUN && r.err.find("stack overflow") != std::string::npos,
          "recursion: '" + r.err + "'");
    // tail calls reuse the frame: a million of them need no stack
    const Run t = run("local function f(n) if n == 0 then return 'done' end return f(n - 1) end "
                      "print(f(1000000))");
    check(t.status == JKL_OK && t.out == "done\n", "tail calls: " + t.err);
    // a __index function calling itself: the host-call limit
    const Run c = run(
        "local t = setmetatable({}, {__index = function(t, k) return t[k] end}) local _ = t.x");
    check(c.status == JKL_ERRRUN && c.err.find("C stack overflow") != std::string::npos,
          "host calls: " + c.err);
    const std::string deep = "local x = " + std::string(300, '(') + "1" + std::string(300, ')');
    const Run d = run(deep);
    check(d.status != JKL_OK && d.err.find("C stack overflow") != std::string::npos,
          "nesting: " + d.err);
    // Left-deep chains parse without nesting but evaluate recursively: 60,000 terms stop at the
    // evaluation depth limit instead of overflowing the native stack; 3,000 terms run.
    const auto chain = [](const char* head, const char* link, int n) {
        std::string s = head;
        for(int i = 0; i < n; ++i)
        {
            s += link;
        }
        return s;
    };
    for(const auto& [what, code] : {
            std::pair{"+ chain", chain("local a = 1 local x = a", " + a", 60000)},
            std::pair{"index chain", chain("local t = {} t.b = t local x = t", ".b", 60000)},
            std::pair{"and chain", chain("local a = 1 local x = a", " and a", 60000)},
            std::pair{"call chain",
                      chain("local function f() return f end local x = f", "()", 60000)},
            std::pair{
                "method chain",
                chain("local t = {} function t:m() return self end local x = t", ":m()", 60000)},
        })
    {
        const Run c2 = run(code);
        check(c2.status == JKL_ERRRUN && c2.err.find("C stack overflow") != std::string::npos,
              std::string("nesting: ") + what + ": " + c2.err.substr(0, 200));
    }
    const Run ok = run(chain("local a = 1 local x = a", " + a", 3000) + " print(x)");
    check(ok.status == JKL_OK && ok.out == "3001\n", "nesting: a 3,000-term chain runs: " + ok.err);
}

std::string repeat(const std::string& s, int n)
{
    std::string out;
    for(int i = 0; i < n; ++i)
    {
        out += s;
    }
    return out;
}

// Native stack use is the call depth times the blocks nested in each call: 190 nested blocks in a function that
// recurses 990 deep (each limit alone allows it) stop at the evaluation depth limit instead of overflowing the
// native stack; 20 nested blocks recursing 100 deep run.
void testBlocksTimesCallDepth()
{
    const auto nested = [](int blocks, int depth) {
        return "local function f(k) " + repeat("do ", blocks) + "if k > 0 then f(k - 1) end "
               + repeat("end ", blocks) + "end f(" + std::to_string(depth) + ") print('ran')";
    };
    const Run deep = run(nested(190, 990));
    check(deep.status == JKL_ERRRUN && deep.err.find("C stack overflow") != std::string::npos,
          "blocks x calls: " + deep.err.substr(0, 200));
    const Run ok = run(nested(20, 100));
    check(ok.status == JKL_OK && ok.out == "ran\n", "blocks x calls: 20 x 100 runs: " + ok.err);
}

// Work proportional to a size the kernel chose costs a step per element, so it stays within the step budget: an
// expansion of varargs and their copy into a call, table.unpack, and the O(len) string functions. Each loop below
// costs about a million steps by element and a few thousand by call.
void testStepsPerElement()
{
    const std::string table = "local t = {} for i = 1, 1000 do t[i] = i end ";
    std::string literal = "1";
    for(int i = 2; i <= 200; ++i)
    {
        literal += "," + std::to_string(i);
    }
    for(const auto& [what, code] : {
            std::pair{"varargs",
                      "local function f(...) return select('#', ...) end for r = 1, 3000 do f("
                          + literal + ") end"},
            std::pair{"table.unpack", table + "for r = 1, 1000 do local a = table.unpack(t) end"},
            std::pair{"string.rep", std::string("local s = string.rep('a', 1000000)")},
            std::pair{"string.upper",
                      std::string(
                          "local s = ('a'):rep(1000) for r = 1, 1000 do local u = s:upper() end")},
            std::pair{
                "string.reverse",
                std::string(
                    "local s = ('a'):rep(1000) for r = 1, 1000 do local u = s:reverse() end")},
            std::pair{
                "string.byte",
                std::string(
                    "local s = ('a'):rep(1000) for r = 1, 1000 do local u = s:byte(1, -1) end")},
        })
    {
        gSteps = 0;
        gStepLimit = 500000;
        const Run r = run(code, nullptr, 1);
        check(r.status == JKL_ERRRUN && r.err.find("step budget") != std::string::npos,
              std::string("steps per element: ") + what + " (" + r.err + ", "
                  + std::to_string(gSteps) + " steps)");
    }
    gStepLimit = 0;
}

// The value stack, a call's varargs and the concatenation buffers are budgeted memory: a recursion carrying 50,000
// varargs 15 deep needs more than 12 MiB of them and stops at a 6 MiB cap, and concatenating one shared 2 MiB string
// 150 times fails at a 64 MiB cap before a 300 MiB buffer is built.
void testInterpreterMemoryIsBudgeted()
{
    const uint64_t before = jitkc::worker::proc::maxRssKb();
    for(const auto& [what, code] : {
            std::pair{"table.concat",
                      std::string("local s = string.rep('x', 2 << 20) local t = {} for i = 1, 150 "
                                  "do t[i] = s end "
                                  "local c = table.concat(t)")},
            std::pair{"..",
                      "local s = string.rep('x', 2 << 20) local c = s" + repeat(" .. s", 149)},
        })
    {
        Memory m;
        m.cap = size_t(64) << 20;
        const Run r = run(code, &m);
        check(r.status == JKL_ERRMEM && m.hit, std::string("budget: ") + what + " (" + r.err + ")");
    }
    // The process's peak (KiB; 0 where it is unknown): the 300 MiB results were never built outside the budget.
    const uint64_t after = jitkc::worker::proc::maxRssKb();
    check(after - before < uint64_t{200} * 1024,
          "budget: concatenation buffers grew the process by "
              + std::to_string((after - before) / 1024) + " MiB");
    Memory m;
    m.cap = size_t(6) << 20;
    const Run r = run("local t = {} for i = 1, 50000 do t[i] = i end "
                      "local function f(n, ...) if n == 0 then return select('#', ...) end "
                      "return 1 + f(n - 1, ...) end local x = f(15, table.unpack(t))",
                      &m);
    check(r.status == JKL_ERRMEM && m.hit, "budget: stack and varargs (" + r.err + ")");
    check(m.used == 0, "budget: stack and varargs returned after the error");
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
    jkl_State* l = jkl_newstate(countingAlloc, &m);
    jklL_requiref(l, JKL_GNAME, jklopen_base, 1);
    jkl_pop(l, 1);
    const int top = jkl_gettop(l);
    for(int i = 0; i < 100; ++i)
    {
        const std::string code
            = "local t = {} for i = 1, 10 do t[i] = {} end error('e" + std::to_string(i) + "')";
        jklL_loadbuffer(l, code.data(), code.size(), "@e.lua");
        const int st = jkl_pcall(l, 0, 0, 0);
        check(st == JKL_ERRRUN && jkl_gettop(l) == top + 1, "recovery: one error value left");
        jkl_pop(l, 1);
    }
    check(jkl_gettop(l) == top, "recovery: stack restored");
    jkl_close(l);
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
    // First: it reads the process's peak memory, which later cases raise.
    testInterpreterMemoryIsBudgeted();
    testCloseFreesEverything();
    testMemoryCap();
    testStepBudget();
    testRecursionAndNesting();
    testBlocksTimesCallDepth();
    testStepsPerElement();
    testDeterministicIteration();
    testThreads();
    testErrorRecovery();
    testNames();
    testLengthOfHoles();
    std::printf("%s (%d failures)\n", gFailures == 0 ? "PASS" : "FAIL", gFailures);
    return gFailures == 0 ? 0 : 1;
}
