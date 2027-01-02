// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jkl interpreter state: the value stack, call frames, errors, budgets, and the language's operations.
//
// Evaluation walks the syntax tree. Each Lua-language function call is a frame whose locals live in stack slots
// (a captured local's slot holds its cell); host functions see their arguments as the embedding API's stack
// indices. Errors are C++ exceptions (LangError) carrying the error value; a protected call (pcall) catches them.
// The message handler of the innermost protected call runs where the error is raised, before unwinding, so a
// traceback sees every frame.
#pragma once

#include "jkl/ast.h"
#include "jkl/object.h"

#include <algorithm>
#include <array>
#include <string>
#include <string_view>
#include <vector>

namespace jitkc::jkl
{

using AllocFn = void* (*)(void* ud, void* ptr, size_t osize, size_t nsize);

enum Status : int
{
    ST_OK = 0,
    ST_YIELD = 1,
    ST_ERRRUN = 2,
    ST_ERRSYNTAX = 3,
    ST_ERRMEM = 4,
    ST_ERRERR = 5
};

constexpr int MULTRET = -1;
constexpr int MAX_C_LEVELS = 200; // nested host calls and syntax levels ("C stack overflow")
constexpr int MAX_LUA_DEPTH = 1000; // nested language calls ("stack overflow")
// Native recursion of the evaluator, across calls ("C stack overflow"): every nested expression evaluation and every
// nested block counts. Left-deep chains (a + a + ..., t.b.b..., f()()...) parse without nesting but evaluate
// recursively, so the parser's MAX_C_LEVELS cannot bound them; and the native stack a deep recursion takes is its
// call depth times the blocks nested in each call, which MAX_C_LEVELS and MAX_LUA_DEPTH bound only one each.
constexpr int MAX_EVAL_DEPTH = 4000;
constexpr size_t MAX_STACK = 1000000;

// An error unwinding to the innermost protected call; the error value is State::errorValue().
struct LangError
{
    int status;
};

// How a function was called, as diagnostics name it: what = "global", "local", "method", "field", "upvalue",
// "constant", "for iterator", "metamethod"; null = unknown (called from a host function, or a tail call).
struct CallSite
{
    const char* what = nullptr;
    std::string name;
};

struct CallInfo
{
    Value func;
    size_t funcIdx = 0;
    size_t base = 0; // first argument (host functions) or first local slot (language functions)
    int line = -1; // language functions: the line running now
    bool isLua = false;
    bool tail = false; // reached through a tail call
    CallSite site;
    // The language function's extra arguments, in the state's budgeted memory.
    SVec<Value> varargs;

    explicit CallInfo(State* st)
        : varargs(StateAlloc<Value>(st))
    {
    }
};

enum class Event : uint8_t
{
    INDEX,
    NEWINDEX,
    ADD,
    SUB,
    MUL,
    MOD,
    POW,
    DIV,
    IDIV,
    BAND,
    BOR,
    BXOR,
    SHL,
    SHR,
    UNM,
    BNOT,
    LT,
    LE,
    CONCAT,
    CALL,
    EQ,
    LEN,
    TOSTRING,
    NAME,
    METATABLE,
    PAIRS,
    COUNT
};

class State
{
public:
    using HookFn = void (*)(State*, void* ar);

    State(AllocFn f, void* ud);
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    State(State&&) = delete;
    State& operator=(State&&) = delete;
    ~State();

    // ---- memory
    void* allocRaw(size_t n);
    void freeRaw(void* p, size_t n) noexcept;
    AllocFn allocFn() const
    {
        return _allocf;
    }
    void* allocUd() const
    {
        return _ud;
    }
    [[noreturn]] void memoryError();
    // Raises the memory error now if the budget cannot hold `n` more bytes.
    void allocCheck(size_t n)
    {
        freeRaw(allocRaw(n), n);
    }
    void destroy(Obj* o) noexcept; // count reached zero

    // ---- objects
    Value newString(std::string_view s);
    Value newTable(size_t narr = 0);
    Value newUserdata(size_t size);
    Value newClosure(const Proto* p, Chunk* chunk);
    Cell* newCell(Value v);
    Chunk* newChunk();
    Value eventName(Event e) const
    {
        return _events.at(static_cast<size_t>(e));
    }

    // ---- registry, globals, metatables
    Value registry;
    Value globals;
    Value loaded; // registry._LOADED
    Value stringMeta; // the metatable of strings (nil until the string library sets it)
    Value getMetatable(const Value& v) const; // nil if none
    Value metaField(const Value& v, Event e) const; // raw field of the metatable
    std::string typeName(const Value& v) const; // __name of the metatable when it is a string
    static const char* kindName(Kind k);

    // ---- stack and frames, in the state's budgeted memory
    SVec<Value> stack; // top = stack.size()
    SVec<CallInfo> cis; // cis[0] is the host's frame
    size_t top() const
    {
        return stack.size();
    }
    CallInfo& ci()
    {
        return cis.back();
    }

    // ---- errors
    Value& errorValue()
    {
        return _err;
    }
    // Raises `err` (runs the message handler of the innermost protected call first).
    [[noreturn]] void throwValue(Value err);
    // A runtime error: "src:line: msg" when a language function is running.
    [[noreturn]] void runError(const std::string& msg);
    std::string where(int level) const; // "src:line: " of the function at `level`, or ""
    void enterCLevel();
    void leaveCLevel()
    {
        --_nCcalls;
    }
    int cLevels() const
    {
        return _nCcalls;
    }

    // ---- calls
    // Calls stack[funcIdx] with the values above it; leaves `nresults` results (MULTRET: all) at funcIdx.
    // countC: a call through the host or a metamethod (counts toward MAX_C_LEVELS).
    void call(size_t funcIdx, int nresults, const CallSite* site, bool countC);
    // A protected call: returns the status; on error, the stack is cut to funcIdx and the error value pushed.
    // errfunc: stack index of the message handler, or NO_HANDLER.
    int pcall(size_t funcIdx, int nresults, size_t errfunc);
    // Parses a chunk and pushes its function (its first upvalue, _ENV, is the globals), or pushes the error
    // message. Returns the status.
    int load(std::string_view src, const std::string& chunkName);

    // ---- language operations, with metamethods (used by the API and the libraries)
    Value index(const Value& t, const Value& k, const Expr* name = nullptr);
    void setIndex(const Value& t, const Value& k, const Value& v, const Expr* name = nullptr);
    void rawSet(Table* t, const Value& k, const Value& v); // raises "index is nil" / "index is NaN"
    bool equal(const Value& a, const Value& b);
    bool lessThan(const Value& a, const Value& b);
    bool lessEqual(const Value& a, const Value& b);
    Value arith(
        Op op, const Value& a, const Value& b, const Expr* ea = nullptr, const Expr* eb = nullptr);
    Value length(const Value& v, const Expr* name = nullptr);
    // Concatenates vals (all of them, as the .. operator does).
    Value concat(std::vector<Value>& vals, const std::vector<Expr*>* names = nullptr);
    std::string toStringBasic(const Value& v) const; // tostring without __tostring

    // ---- debug
    struct FrameInfo
    {
        std::string source = "=[C]";
        std::string shortSrc = "[C]";
        int currentLine = -1;
        int lineDefined = -1;
        int lastLineDefined = -1;
        const char* what = "C";
        const char* namewhat = "";
        std::string name;
        bool hasName = false;
        bool tail = false;
    };
    static FrameInfo functionInfo(const Value& f); // "S" information of a function
    // Frame at `level` (0 = the running function; the host's frame is not a level). False if none.
    bool frameAt(int level, size_t& ciIndex) const;
    FrameInfo frameInfo(size_t ciIndex) const;
    // Traceback text from `level` on (jklL_traceback's format).
    std::string traceback(const std::string* msg, int level);
    // A name for a function from the loaded modules ("print", "string.sub"), or empty.
    std::string globalFuncName(const Value& f) const;

    // ---- hooks and budgets
    void setHook(HookFn f, int count)
    {
        _hook = f;
        _hookCount = count;
        _hookLeft = count;
    }
    HookFn hook() const
    {
        return _hook;
    }
    // The embedding API's hook, called by its trampoline (any function type; cast back before calling).
    using GenericFn = void (*)();
    void setHookTarget(GenericFn f)
    {
        _hookTarget = f;
    }
    GenericFn hookTarget() const
    {
        return _hookTarget;
    }
    // Counts one operation of a host-library loop (table.move, sort, ...) toward the count hook, so a loop
    // inside one host call stays within the step budget.
    void chargeStep()
    {
        step();
    }
    // Counts n operations at once: work proportional to a size the kernel chose (a vararg expansion, an unpack, a
    // string function's bytes) costs one step per element, not one per call.
    void chargeSteps(size_t n)
    {
        if(_hook == nullptr || _hookCount <= 0)
        {
            return;
        }
        while(n > 0)
        {
            const size_t take = std::min(n, static_cast<size_t>(_hookLeft));
            n -= take;
            _hookLeft -= static_cast<int>(take);
            if(_hookLeft == 0)
            {
                _hookLeft = _hookCount;
                runHook();
            }
        }
    }
    Value unaryOp(Op op, const Value& a)
    {
        return unary(op, a, nullptr);
    }

    // ---- error handling for protected calls
    static constexpr size_t NO_HANDLER = SIZE_MAX;
    size_t errFunc = NO_HANDLER; // stack index of the current message handler

private:
    struct Frame
    {
        size_t ci;
        size_t base;
        Closure* cl;
    };
    enum class Flow : uint8_t
    {
        NORMAL,
        BREAK,
        RETURN, // results from retFirst to the top
        TAIL // callee and arguments from retFirst to the top
    };

    void step()
    {
        if(_hook != nullptr && --_hookLeft == 0)
        {
            _hookLeft = _hookCount;
            runHook();
        }
    }
    void runHook();
    void setLine(const Frame& f, int line)
    {
        cis[f.ci].line = line;
    }
    void callNoCount(size_t funcIdx, int nresults, const CallSite* site);
    void runLua(size_t funcIdx, int nresults, const CallSite* site);
    void moveResults(size_t dst, size_t first, int nresults);
    void resolveCall(size_t funcIdx, const CallSite* site);
    [[noreturn]] void callError(size_t funcIdx, const CallSite* site);
    Value callMeta(const Value& f, const Value& a, const Value& b, Event e); // one result
    void callMeta3(const Value& f, const Value& a, const Value& b, const Value& c, Event e);
    CallSite metaSite(Event e) const;

    // evaluation
    Value eval(const Expr* e, Frame& f);
    int evalMulti(const Expr* e, Frame& f); // pushes all values, returns how many
    int evalCall(const Expr* e, Frame& f); // pushes all results
    void pushArgs(const std::vector<Expr*>& args, Frame& f);
    // Pushes exactly `want` values from `exprs` (all are evaluated; the last one may give several).
    void pushAdjusted(const std::vector<Expr*>& exprs, size_t want, Frame& f);
    Value& slot(const Frame& f, const LocalVar* v);
    Value readLocal(const Frame& f, const LocalVar* v);
    void declareLocal(const Frame& f, const LocalVar* v, Value val);
    void assignLocal(const Frame& f, const LocalVar* v, Value val);
    Value makeClosure(const Proto* p, Frame& f);
    Value makeTable(const Expr* e, Frame& f);
    Flow exec(const Block* b, Frame& f);
    Flow execStat(const Stat* s, Frame& f);
    Flow execNumFor(const Stat* s, Frame& f);
    Flow execGenFor(const Stat* s, Frame& f);
    void execAssign(const Stat* s, Frame& f);
    bool compare(Op op, const Value& a, const Value& b);
    Value unary(Op op, const Value& a, const Expr* ea);

    // errors with names
    std::string varInfo(const Expr* e) const;
    [[noreturn]] void typeError(const Value& v, const char* op, const Expr* name);
    [[noreturn]] void
        opError(const Value& a, const Value& b, const Expr* ea, const Expr* eb, const char* msg);
    [[noreturn]] void intError(const Value& a, const Value& b, const Expr* ea, const Expr* eb);
    [[noreturn]] void orderError(const Value& a, const Value& b);
    Value tryBinTM(const Value& a, const Value& b, Event ev, const Expr* ea, const Expr* eb);
    bool tryOrderTM(const Value& a, const Value& b, Event ev);

    AllocFn _allocf;
    void* _ud;
    Obj _all; // sentinel of the list of live objects
    std::vector<Obj*> _dead; // released objects not yet destroyed
    bool _draining = false;
    bool _closing = false;
    Value _err;
    Value _memMsg;
    std::array<Value, static_cast<size_t>(Event::COUNT)> _events;
    HookFn _hook = nullptr;
    GenericFn _hookTarget = nullptr;
    int _hookCount = 0;
    int _hookLeft = 0;
    bool _inHook = false;
    bool _inHandler = false;
    CallSite _tailSite;
    int _nCcalls = 0;
    int _luaDepth = 0;
    int _evalDepth = 0;
    size_t _retFirst = 0;

    template <class T>
    friend struct StateAlloc;
    friend void releaseObj(Obj* o);
    friend struct EvalDepth;
};

// The value's name in diagnostics ("local 'x'", "field 'y'"), from the expression that produced it.
bool exprName(const Expr* e, const char*& what, std::string& name);

template <class T>
T* StateAlloc<T>::allocate(size_t n)
{
    return static_cast<T*>(st->allocRaw(n * sizeof(T)));
}
template <class T>
void StateAlloc<T>::deallocate(T* p, size_t n) noexcept
{
    st->freeRaw(p, n * sizeof(T));
}

} // namespace jitkc::jkl
