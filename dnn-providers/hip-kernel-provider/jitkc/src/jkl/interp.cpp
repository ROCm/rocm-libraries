// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "jkl/interp.h"

#include "jkl/lex.h"
#include "jkl/number.h"
#include "jkl/parse.h"

#include <cmath>
#include <cstdio>
#include <new>

namespace jitkc::jkl
{

namespace
{

constexpr std::array<const char*, static_cast<size_t>(Event::COUNT)> EVENT_NAMES
    = {"__index", "__newindex", "__add",  "__sub",       "__mul",    "__mod",  "__pow",
       "__div",   "__idiv",     "__band", "__bor",       "__bxor",   "__shl",  "__shr",
       "__unm",   "__bnot",     "__lt",   "__le",        "__concat", "__call", "__eq",
       "__len",   "__tostring", "__name", "__metatable", "__pairs"};

constexpr int MAX_TAG_LOOP = 2000;
constexpr int FLUSH = 50; // positional constructor items stored together

Event arithEvent(Op op)
{
    switch(op)
    {
    case Op::ADD:
        return Event::ADD;
    case Op::SUB:
        return Event::SUB;
    case Op::MUL:
        return Event::MUL;
    case Op::MOD:
        return Event::MOD;
    case Op::POW:
        return Event::POW;
    case Op::DIV:
        return Event::DIV;
    case Op::IDIV:
        return Event::IDIV;
    case Op::BAND:
        return Event::BAND;
    case Op::BOR:
        return Event::BOR;
    case Op::BXOR:
        return Event::BXOR;
    case Op::SHL:
        return Event::SHL;
    case Op::SHR:
        return Event::SHR;
    case Op::NEG:
        return Event::UNM;
    default:
        return Event::BNOT;
    }
}

bool isBitwise(Op op)
{
    return op == Op::BAND || op == Op::BOR || op == Op::BXOR || op == Op::SHL || op == Op::SHR
           || op == Op::BNOT;
}

int64_t wrapAdd(int64_t a, int64_t b)
{
    return static_cast<int64_t>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b));
}
int64_t wrapSub(int64_t a, int64_t b)
{
    return static_cast<int64_t>(static_cast<uint64_t>(a) - static_cast<uint64_t>(b));
}
int64_t wrapMul(int64_t a, int64_t b)
{
    return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
}

// Integer constant value of a constant expression the reference implementation folds (for diagnostics names).
bool constInt(const Expr* e, int64_t& out)
{
    if(e->k == EK::INT)
    {
        out = e->ival;
        return true;
    }
    if(e->k == EK::UNARY && (e->op == Op::NEG || e->op == Op::BNOT))
    {
        int64_t a = 0;
        if(!constInt(e->a, a))
        {
            return false;
        }
        out = e->op == Op::NEG ? wrapSub(0, a) : ~a;
        return true;
    }
    if(e->k == EK::ARITH)
    {
        int64_t a = 0;
        int64_t b = 0;
        if(!constInt(e->a, a) || !constInt(e->b, b))
        {
            return false;
        }
        switch(e->op)
        {
        case Op::ADD:
            out = wrapAdd(a, b);
            return true;
        case Op::SUB:
            out = wrapSub(a, b);
            return true;
        case Op::MUL:
            out = wrapMul(a, b);
            return true;
        case Op::IDIV:
            if(b == 0)
            {
                return false;
            }
            out = intFloorDiv(a, b);
            return true;
        case Op::MOD:
            if(b == 0)
            {
                return false;
            }
            out = intMod(a, b);
            return true;
        case Op::BAND:
            out = a & b;
            return true;
        case Op::BOR:
            out = a | b;
            return true;
        case Op::BXOR:
            out = a ^ b;
            return true;
        case Op::SHL:
            out = shiftLeft(a, b);
            return true;
        case Op::SHR:
            out = shiftLeft(a, wrapSub(0, b));
            return true;
        default:
            return false;
        }
    }
    return false;
}

bool isEnvRef(const Expr* e)
{
    return (e->k == EK::LOCAL && e->var->name == "_ENV")
           || (e->k == EK::UPVAL && e->upName == "_ENV");
}

} // namespace

bool exprName(const Expr* e, const char*& what, std::string& name)
{
    while(e->k == EK::PAREN)
    {
        e = e->a;
        if(e->multi())
        {
            return false;
        }
    }
    switch(e->k)
    {
    case EK::LOCAL:
        what = "local";
        name = e->var->name;
        return true;
    case EK::UPVAL:
        what = "upvalue";
        name = e->upName;
        return true;
    case EK::STR:
        what = "constant";
        name = std::string(e->sval.str()->view());
        return true;
    case EK::INDEX:
    {
        int64_t k = 0;
        if(e->b->k == EK::STR)
        {
            what = isEnvRef(e->a) ? "global" : "field";
            name = std::string(e->b->sval.str()->view());
        }
        else if(constInt(e->b, k) && k >= 0 && k <= 255)
        {
            what = "field";
            name = "integer index";
        }
        else
        {
            what = isEnvRef(e->a) ? "global" : "field";
            name = "?";
        }
        return true;
    }
    default:
        return false;
    }
}

// ================================================================ memory and objects

void releaseObj(Obj* o)
{
    State* s = o->st;
    if(s->_closing)
    {
        return;
    }
    s->_dead.push_back(o);
    if(s->_draining)
    {
        return;
    }
    s->_draining = true;
    while(!s->_dead.empty())
    {
        Obj* d = s->_dead.back();
        s->_dead.pop_back();
        s->destroy(d);
    }
    s->_draining = false;
}

void* State::allocRaw(size_t n)
{
    void* p = _allocf(_ud, nullptr, 0, n);
    if(p == nullptr)
    {
        memoryError();
    }
    return p;
}

void State::freeRaw(void* p, size_t n) noexcept
{
    if(p != nullptr)
    {
        _allocf(_ud, p, n, 0);
    }
}

void State::memoryError()
{
    _err = _memMsg;
    throw LangError{ST_ERRMEM};
}

namespace
{

template <class T>
T* link(State* s, Obj& all, T* o, Tag tag, size_t bytes)
{
    o->st = s;
    o->tag = tag;
    o->bytes = bytes;
    o->refs = 0;
    o->gcNext = all.gcNext;
    o->gcPrev = &all;
    all.gcNext->gcPrev = o;
    all.gcNext = o;
    return o;
}

void releaseRaw(Obj* o)
{
    if(o != nullptr && --o->refs == 0)
    {
        releaseObj(o);
    }
}

} // namespace

void State::destroy(Obj* o) noexcept
{
    o->gcPrev->gcNext = o->gcNext;
    o->gcNext->gcPrev = o->gcPrev;
    const size_t bytes = o->bytes;
    switch(o->tag)
    {
    case Tag::STR:
        static_cast<Str*>(o)->~Str();
        break;
    case Tag::TABLE:
    {
        auto* t = static_cast<Table*>(o);
        Table* mt = t->meta;
        t->~Table();
        releaseRaw(mt);
        break;
    }
    case Tag::USERDATA:
    {
        auto* u = static_cast<Userdata*>(o);
        Table* mt = u->meta;
        u->~Userdata();
        releaseRaw(mt);
        break;
    }
    case Tag::CLOSURE:
    {
        auto* c = static_cast<Closure*>(o);
        const std::vector<Cell*> ups = std::move(c->up);
        Chunk* ck = c->chunk;
        c->~Closure();
        for(Cell* u : ups)
        {
            releaseRaw(u);
        }
        releaseRaw(ck);
        break;
    }
    case Tag::CELL:
        static_cast<Cell*>(o)->~Cell();
        break;
    case Tag::CHUNK:
        static_cast<Chunk*>(o)->~Chunk();
        break;
    default:
        break;
    }
    freeRaw(o, bytes);
}

Value State::newString(std::string_view s)
{
    const size_t bytes = sizeof(Str) + s.size() + 1;
    void* mem = allocRaw(bytes);
    auto* o = link(this, _all, new(mem) Str(), Tag::STR, bytes);
    o->len = s.size();
    if(!s.empty())
    {
        std::memcpy(o->data(), s.data(), s.size());
    }
    o->data()[s.size()] = '\0';
    o->hash = strHash(s);
    return Value::object(o);
}

Value State::newTable(size_t narr)
{
    void* mem = allocRaw(sizeof(Table));
    auto* t = link(this, _all, new(mem) Table(this), Tag::TABLE, sizeof(Table));
    Value v = Value::object(t);
    if(narr > 0)
    {
        t->arr.reserve(narr);
    }
    return v;
}

Value State::newUserdata(size_t size)
{
    const size_t bytes = sizeof(Userdata) + size;
    void* mem = allocRaw(bytes);
    auto* u = link(this, _all, new(mem) Userdata(), Tag::USERDATA, bytes);
    u->size = size;
    std::memset(u->data(), 0, size);
    return Value::object(u);
}

Cell* State::newCell(Value v)
{
    void* mem = allocRaw(sizeof(Cell));
    auto* c = link(this, _all, new(mem) Cell(), Tag::CELL, sizeof(Cell));
    c->v = std::move(v);
    return c;
}

Chunk* State::newChunk()
{
    void* mem = allocRaw(sizeof(Chunk));
    return link(this, _all, new(mem) Chunk(), Tag::CHUNK, sizeof(Chunk));
}

Value State::newClosure(const Proto* p, Chunk* chunk)
{
    void* mem = allocRaw(sizeof(Closure));
    auto* c = link(this, _all, new(mem) Closure(), Tag::CLOSURE, sizeof(Closure));
    Value v = Value::object(c);
    c->proto = p;
    c->chunk = chunk;
    ++chunk->refs;
    c->up.reserve(p->ups.size());
    return v;
}

// ================================================================ state

State::State(AllocFn f, void* ud)
    : stack(StateAlloc<Value>(this))
    , cis(StateAlloc<CallInfo>(this))
    , _allocf(f)
    , _ud(ud)
{
    _all.gcPrev = &_all;
    _all.gcNext = &_all;
    stack.reserve(256);
    cis.emplace_back(this); // the host's frame
    _memMsg = newString("not enough memory");
    for(size_t i = 0; i < EVENT_NAMES.size(); ++i)
    {
        _events.at(i) = newString(EVENT_NAMES.at(i));
    }
    registry = newTable();
    globals = newTable();
    loaded = newTable();
    registry.table()->set(Value::integer(2), globals);
    registry.table()->set(newString("_LOADED"), loaded);
}

State::~State()
{
    _closing = true;
    // The stack and the frames live in budgeted memory: return it while the allocator is still the state's.
    SVec<Value>(StateAlloc<Value>(this)).swap(stack);
    SVec<CallInfo>(StateAlloc<CallInfo>(this)).swap(cis);
    registry = Value();
    globals = Value();
    loaded = Value();
    stringMeta = Value();
    _err = Value();
    _memMsg = Value();
    for(Value& e : _events)
    {
        e = Value();
    }
    // Every object left is unreachable or in a cycle: clear the values objects hold (no object is freed while
    // counts drop), then free them all.
    for(Obj* o = _all.gcNext; o != &_all; o = o->gcNext)
    {
        switch(o->tag)
        {
        case Tag::TABLE:
        {
            auto* t = static_cast<Table*>(o);
            t->arr.clear();
            t->nodes.clear();
            t->meta = nullptr;
            break;
        }
        case Tag::USERDATA:
            static_cast<Userdata*>(o)->meta = nullptr;
            break;
        case Tag::CLOSURE:
            static_cast<Closure*>(o)->up.clear();
            static_cast<Closure*>(o)->chunk = nullptr;
            break;
        case Tag::CELL:
            static_cast<Cell*>(o)->v = Value();
            break;
        case Tag::CHUNK:
        {
            auto* c = static_cast<Chunk*>(o);
            c->exprs.clear();
            break;
        }
        default:
            break;
        }
    }
    while(_all.gcNext != &_all)
    {
        destroy(_all.gcNext);
    }
}

Value State::getMetatable(const Value& v) const
{
    switch(v.tag())
    {
    case Tag::TABLE:
        return v.table()->meta != nullptr ? Value::object(v.table()->meta) : Value();
    case Tag::USERDATA:
        return v.userdata()->meta != nullptr ? Value::object(v.userdata()->meta) : Value();
    case Tag::STR:
        return stringMeta;
    default:
        return {};
    }
}

Value State::metaField(const Value& v, Event e) const
{
    const Table* mt = nullptr;
    if(v.isTable())
    {
        mt = v.table()->meta;
    }
    else if(v.tag() == Tag::USERDATA)
    {
        mt = v.userdata()->meta;
    }
    else if(v.isStr() && stringMeta.isTable())
    {
        mt = stringMeta.table();
    }
    if(mt == nullptr)
    {
        return {};
    }
    return mt->get(eventName(e));
}

const char* State::kindName(Kind k)
{
    switch(k)
    {
    case Kind::NONE:
        return "no value";
    case Kind::NIL:
        return "nil";
    case Kind::BOOLEAN:
        return "boolean";
    case Kind::LIGHT:
    case Kind::USERDATA:
        return "userdata";
    case Kind::NUMBER:
        return "number";
    case Kind::STRING:
        return "string";
    case Kind::TABLE:
        return "table";
    case Kind::FUNCTION:
        return "function";
    }
    return "?";
}

std::string State::typeName(const Value& v) const
{
    if(v.isTable() || v.tag() == Tag::USERDATA)
    {
        const Value n = metaField(v, Event::NAME);
        if(n.isStr())
        {
            return std::string(n.str()->view());
        }
    }
    return kindName(v.kind());
}

// ================================================================ errors

void State::throwValue(Value err)
{
    if(errFunc != NO_HANDLER && !_inHandler)
    {
        _inHandler = true;
        const size_t fi = stack.size();
        stack.push_back(stack[errFunc]);
        stack.push_back(std::move(err));
        try
        {
            call(fi, 1, nullptr, true);
        }
        catch(const LangError& e)
        {
            _inHandler = false;
            if(e.status == ST_ERRMEM)
            {
                throw;
            }
            _err = newString("error in error handling");
            throw LangError{ST_ERRERR};
        }
        _inHandler = false;
        err = stack[fi];
        stack.resize(fi);
    }
    _err = std::move(err);
    throw LangError{ST_ERRRUN};
}

void State::runError(const std::string& msg)
{
    if(ci().isLua)
    {
        const Proto* p = ci().func.closure()->proto;
        throwValue(newString(p->shortSrc + ":" + std::to_string(ci().line) + ": " + msg));
    }
    throwValue(newString(msg));
}

void State::enterCLevel()
{
    ++_nCcalls;
    if(_nCcalls >= MAX_C_LEVELS)
    {
        if(_nCcalls == MAX_C_LEVELS)
        {
            runError("C stack overflow");
        }
        if(_nCcalls >= MAX_C_LEVELS / 10 * 11)
        {
            _err = newString("error in error handling");
            throw LangError{ST_ERRERR};
        }
    }
}

std::string State::where(int level) const
{
    size_t i = 0;
    if(frameAt(level, i))
    {
        const FrameInfo fi = frameInfo(i);
        if(fi.currentLine > 0)
        {
            return fi.shortSrc + ":" + std::to_string(fi.currentLine) + ": ";
        }
    }
    return "";
}

std::string State::varInfo(const Expr* e) const
{
    const char* what = nullptr;
    std::string name;
    if(e != nullptr && cis.back().isLua && exprName(e, what, name))
    {
        return std::string(" (") + what + " '" + name + "')";
    }
    return "";
}

void State::typeError(const Value& v, const char* op, const Expr* name)
{
    runError(std::string("attempt to ") + op + " a " + typeName(v) + " value" + varInfo(name));
}

void State::opError(const Value& a, const Value& b, const Expr* ea, const Expr* eb, const char* msg)
{
    if(!a.isNumber())
    {
        typeError(a, msg, ea); // the first operand is wrong
    }
    typeError(b, msg, eb);
}

void State::intError(const Value& a, const Value& /*b*/, const Expr* ea, const Expr* eb)
{
    int64_t tmp = 0;
    const Expr* e = valueToInt(a, tmp) ? eb : ea;
    runError("number" + varInfo(e) + " has no integer representation");
}

void State::orderError(const Value& a, const Value& b)
{
    const std::string t1 = typeName(a);
    const std::string t2 = typeName(b);
    if(t1 == t2)
    {
        runError("attempt to compare two " + t1 + " values");
    }
    runError("attempt to compare " + t1 + " with " + t2);
}

// ================================================================ calls

CallSite State::metaSite(Event e) const
{
    CallSite s;
    if(cis.back().isLua)
    {
        s.what = "metamethod";
        s.name = EVENT_NAMES.at(static_cast<size_t>(e)) + 2;
    }
    return s;
}

Value State::callMeta(const Value& f, const Value& a, const Value& b, Event e)
{
    const CallSite site = metaSite(e);
    const size_t fi = stack.size();
    stack.push_back(f);
    stack.push_back(a);
    stack.push_back(b);
    call(fi, 1, &site, true);
    Value r = std::move(stack[fi]);
    stack.resize(fi);
    return r;
}

void State::callMeta3(const Value& f, const Value& a, const Value& b, const Value& c, Event e)
{
    const CallSite site = metaSite(e);
    const size_t fi = stack.size();
    stack.push_back(f);
    stack.push_back(a);
    stack.push_back(b);
    stack.push_back(c);
    call(fi, 0, &site, true);
    stack.resize(fi);
}

void State::callError(size_t funcIdx, const CallSite* site)
{
    const Value o = stack[funcIdx];
    std::string extra;
    if(site != nullptr && site->what != nullptr)
    {
        extra = std::string(" (") + site->what + " '" + site->name + "')";
    }
    runError("attempt to call a " + typeName(o) + " value" + extra);
}

void State::resolveCall(size_t funcIdx, const CallSite* site)
{
    while(!stack[funcIdx].isFunction())
    {
        Value tm = metaField(stack[funcIdx], Event::CALL);
        if(tm.isNil())
        {
            callError(funcIdx, site);
        }
        stack.insert(stack.begin() + static_cast<std::ptrdiff_t>(funcIdx), std::move(tm));
    }
}

void State::moveResults(size_t dst, size_t first, int nresults)
{
    const size_t n = stack.size() - first;
    if(dst != first)
    {
        for(size_t i = 0; i < n; ++i)
        {
            stack[dst + i] = std::move(stack[first + i]);
        }
    }
    if(nresults == MULTRET)
    {
        stack.resize(dst + n);
    }
    else
    {
        stack.resize(dst + static_cast<size_t>(nresults));
        for(auto i = static_cast<ptrdiff_t>(n); i < nresults; ++i)
        {
            stack[dst + static_cast<size_t>(i)] = Value();
        }
    }
}

void State::call(size_t funcIdx, int nresults, const CallSite* site, bool countC)
{
    if(countC)
    {
        enterCLevel();
    }
    callNoCount(funcIdx, nresults, site);
    if(countC)
    {
        leaveCLevel();
    }
}

void State::callNoCount(size_t funcIdx, int nresults, const CallSite* site)
{
    resolveCall(funcIdx, site);
    if(stack[funcIdx].tag() == Tag::HOSTFN)
    {
        const HostFn fn = stack[funcIdx].fn();
        CallInfo ci(this);
        ci.func = stack[funcIdx];
        ci.funcIdx = funcIdx;
        ci.base = funcIdx + 1;
        if(site != nullptr)
        {
            ci.site = *site;
        }
        cis.push_back(std::move(ci));
        const int n = fn(this);
        const size_t first = stack.size() - static_cast<size_t>(n);
        cis.pop_back();
        moveResults(funcIdx, first, nresults);
        return;
    }
    runLua(funcIdx, nresults, site);
}

void State::runLua(size_t funcIdx, int nresults, const CallSite* site)
{
    CallSite cs = site != nullptr ? *site : CallSite{};
    bool tail = false;
    for(;;)
    {
        Closure* cl = stack[funcIdx].closure();
        const Proto* p = cl->proto;
        if(_luaDepth >= MAX_LUA_DEPTH)
        {
            runError("stack overflow");
        }
        ++_luaDepth;
        const size_t base = funcIdx + 1;
        const size_t nargs = stack.size() - base;
        const size_t np = p->params.size();
        CallInfo ci(this);
        ci.func = stack[funcIdx];
        ci.funcIdx = funcIdx;
        ci.base = base;
        ci.isLua = true;
        ci.line = p->lineDefined;
        ci.tail = tail;
        ci.site = std::move(cs);
        if(p->vararg && nargs > np)
        {
            // Copied per call: as many steps as values.
            step();
            chargeSteps(nargs - np);
            ci.varargs.assign(stack.begin() + static_cast<std::ptrdiff_t>(base + np), stack.end());
        }
        cis.push_back(std::move(ci));
        if(base + static_cast<size_t>(p->maxSlots) > MAX_STACK)
        {
            runError("stack overflow");
        }
        stack.resize(base + static_cast<size_t>(p->maxSlots));
        for(size_t i = nargs; i < np; ++i)
        {
            stack[base + i] = Value();
        }
        Frame f{.ci = cis.size() - 1, .base = base, .cl = cl};
        for(const LocalVar* v : p->params)
        {
            if(v->captured)
            {
                Value& s = stack[base + static_cast<size_t>(v->slot)];
                s = Value::object(newCell(std::move(s)));
            }
        }
        const Flow fl = exec(p->body, f);
        size_t first = stack.size();
        if(fl == Flow::TAIL)
        {
            const size_t cf = _retFirst;
            const CallSite ts = _tailSite;
            resolveCall(cf, &ts);
            if(stack[cf].tag() == Tag::CLOSURE)
            {
                // the callee replaces this frame
                const size_t n = stack.size() - cf;
                for(size_t i = 0; i < n; ++i)
                {
                    stack[funcIdx + i] = std::move(stack[cf + i]);
                }
                stack.resize(funcIdx + n);
                cis.pop_back();
                --_luaDepth;
                tail = true;
                cs = CallSite{};
                continue;
            }
            callNoCount(cf, MULTRET, &ts); // a host function runs above this frame
            first = cf;
        }
        if(fl == Flow::RETURN)
        {
            first = _retFirst;
        }
        cis.pop_back();
        --_luaDepth;
        moveResults(funcIdx, first, nresults);
        return;
    }
}

int State::pcall(size_t funcIdx, int nresults, size_t errfunc)
{
    const size_t savedCis = cis.size();
    const size_t savedErrFunc = errFunc;
    const int savedC = _nCcalls;
    const int savedDepth = _luaDepth;
    const bool savedHandler = _inHandler;
    errFunc = errfunc;
    try
    {
        call(funcIdx, nresults, nullptr, true);
        errFunc = savedErrFunc;
        return ST_OK;
    }
    catch(const LangError& e)
    {
        cis.erase(cis.begin() + static_cast<std::ptrdiff_t>(savedCis), cis.end());
        errFunc = savedErrFunc;
        _nCcalls = savedC;
        _luaDepth = savedDepth;
        _inHandler = savedHandler;
        _inHook = false;
        stack.resize(funcIdx);
        stack.push_back(_err);
        return e.status;
    }
}

int State::load(std::string_view src, const std::string& chunkName)
{
    const int savedC = _nCcalls;
    const size_t savedCis = cis.size();
    const size_t savedTop = stack.size();
    try
    {
        Chunk* ck = newChunk();
        const Value hold = Value::object(ck); // keeps the chunk alive while it parses
        parseChunk(this, ck, src, chunkName);
        Value f = newClosure(ck->main, ck);
        f.closure()->up.push_back(newCell(globals));
        ++f.closure()->up.back()->refs;
        stack.push_back(std::move(f));
        return ST_OK;
    }
    catch(const SyntaxError& e)
    {
        _nCcalls = savedC;
        cis.erase(cis.begin() + static_cast<std::ptrdiff_t>(savedCis), cis.end());
        stack.resize(savedTop);
        stack.push_back(newString(e.msg));
        return ST_ERRSYNTAX;
    }
    catch(const LangError& e)
    {
        _nCcalls = savedC;
        cis.erase(cis.begin() + static_cast<std::ptrdiff_t>(savedCis), cis.end());
        stack.resize(savedTop);
        stack.push_back(_err);
        return e.status;
    }
}

void State::runHook()
{
    if(_inHook)
    {
        return;
    }
    _inHook = true;
    _hook(this, nullptr);
    _inHook = false;
}

// ================================================================ operations

void State::rawSet(Table* t, const Value& k, const Value& v)
{
    if(k.isNil())
    {
        runError("table index is nil");
    }
    if(k.isFloat() && std::isnan(k.n()))
    {
        runError("table index is NaN");
    }
    t->set(k, v);
}

Value State::index(const Value& t, const Value& k, const Expr* name)
{
    Value cur = t;
    const Expr* nm = name;
    for(int loop = 0; loop < MAX_TAG_LOOP; ++loop)
    {
        Value tm;
        if(cur.isTable())
        {
            Value v = cur.table()->get(k);
            if(!v.isNil())
            {
                return v;
            }
            tm = metaField(cur, Event::INDEX);
            if(tm.isNil())
            {
                return {};
            }
        }
        else
        {
            tm = metaField(cur, Event::INDEX);
            if(tm.isNil())
            {
                typeError(cur, "index", nm);
            }
        }
        if(tm.isFunction())
        {
            return callMeta(tm, cur, k, Event::INDEX);
        }
        cur = std::move(tm);
        nm = nullptr;
    }
    runError("'__index' chain too long; possible loop");
}

void State::setIndex(const Value& t, const Value& k, const Value& v, const Expr* name)
{
    Value cur = t;
    const Expr* nm = name;
    for(int loop = 0; loop < MAX_TAG_LOOP; ++loop)
    {
        Value tm;
        if(cur.isTable())
        {
            Table* tb = cur.table();
            if(!tb->get(k).isNil())
            {
                rawSet(tb, k, v);
                return;
            }
            tm = metaField(cur, Event::NEWINDEX);
            if(tm.isNil())
            {
                rawSet(tb, k, v);
                return;
            }
        }
        else
        {
            tm = metaField(cur, Event::NEWINDEX);
            if(tm.isNil())
            {
                typeError(cur, "index", nm);
            }
        }
        if(tm.isFunction())
        {
            callMeta3(tm, cur, k, v, Event::NEWINDEX);
            return;
        }
        cur = std::move(tm);
        nm = nullptr;
    }
    runError("'__newindex' chain too long; possible loop");
}

bool State::equal(const Value& a, const Value& b)
{
    if(a.tag() != b.tag())
    {
        return a.isNumber() && b.isNumber() && rawEqual(a, b);
    }
    if(a.isTable() || a.tag() == Tag::USERDATA)
    {
        if(a.obj() == b.obj())
        {
            return true;
        }
        Value tm = metaField(a, Event::EQ);
        if(tm.isNil())
        {
            tm = metaField(b, Event::EQ);
        }
        if(tm.isNil())
        {
            return false;
        }
        return callMeta(tm, a, b, Event::EQ).truthy();
    }
    return rawEqual(a, b);
}

namespace
{

constexpr int64_t MAX_EXACT = int64_t{1} << 53;

bool fitsFloat(int64_t i)
{
    return -MAX_EXACT <= i && i <= MAX_EXACT;
}

bool ltIntFloat(int64_t i, double f)
{
    if(fitsFloat(i))
    {
        return static_cast<double>(i) < f;
    }
    int64_t fi = 0;
    if(floatToInt(f, fi, F2I::CEIL))
    {
        return i < fi;
    }
    return f > 0;
}
bool leIntFloat(int64_t i, double f)
{
    if(fitsFloat(i))
    {
        return static_cast<double>(i) <= f;
    }
    int64_t fi = 0;
    if(floatToInt(f, fi, F2I::FLOOR))
    {
        return i <= fi;
    }
    return f > 0;
}
bool ltFloatInt(double f, int64_t i)
{
    if(fitsFloat(i))
    {
        return f < static_cast<double>(i);
    }
    int64_t fi = 0;
    if(floatToInt(f, fi, F2I::FLOOR))
    {
        return fi < i;
    }
    return f < 0;
}
bool leFloatInt(double f, int64_t i)
{
    if(fitsFloat(i))
    {
        return f <= static_cast<double>(i);
    }
    int64_t fi = 0;
    if(floatToInt(f, fi, F2I::CEIL))
    {
        return fi <= i;
    }
    return f < 0;
}

bool numLess(const Value& a, const Value& b, bool orEqual)
{
    if(a.isInt() && b.isInt())
    {
        return orEqual ? a.i() <= b.i() : a.i() < b.i();
    }
    if(a.isFloat() && b.isFloat())
    {
        return orEqual ? a.n() <= b.n() : a.n() < b.n();
    }
    if(a.isInt())
    {
        return orEqual ? leIntFloat(a.i(), b.n()) : ltIntFloat(a.i(), b.n());
    }
    return orEqual ? leFloatInt(a.n(), b.i()) : ltFloatInt(a.n(), b.i());
}

} // namespace

bool State::tryOrderTM(const Value& a, const Value& b, Event ev)
{
    Value tm = metaField(a, ev);
    if(tm.isNil())
    {
        tm = metaField(b, ev);
    }
    if(tm.isNil())
    {
        orderError(a, b);
    }
    return callMeta(tm, a, b, ev).truthy();
}

bool State::lessThan(const Value& a, const Value& b)
{
    if(a.isNumber() && b.isNumber())
    {
        return numLess(a, b, false);
    }
    if(a.isStr() && b.isStr())
    {
        return a.str()->view() < b.str()->view();
    }
    return tryOrderTM(a, b, Event::LT);
}

bool State::lessEqual(const Value& a, const Value& b)
{
    if(a.isNumber() && b.isNumber())
    {
        return numLess(a, b, true);
    }
    if(a.isStr() && b.isStr())
    {
        return a.str()->view() <= b.str()->view();
    }
    return tryOrderTM(a, b, Event::LE);
}

Value State::tryBinTM(const Value& a, const Value& b, Event ev, const Expr* ea, const Expr* eb)
{
    Value tm = metaField(a, ev);
    if(tm.isNil())
    {
        tm = metaField(b, ev);
    }
    if(tm.isNil())
    {
        switch(ev)
        {
        case Event::BAND:
        case Event::BOR:
        case Event::BXOR:
        case Event::SHL:
        case Event::SHR:
        case Event::BNOT:
            if(a.isNumber() && b.isNumber())
            {
                intError(a, b, ea, eb);
            }
            opError(a, b, ea, eb, "perform bitwise operation on");
        default:
            opError(a, b, ea, eb, "perform arithmetic on");
        }
    }
    return callMeta(tm, a, b, ev);
}

Value State::arith(Op op, const Value& a, const Value& b, const Expr* ea, const Expr* eb)
{
    if(isBitwise(op))
    {
        int64_t x = 0;
        int64_t y = 0;
        if(a.isNumber() && b.isNumber() && valueToInt(a, x) && valueToInt(b, y))
        {
            switch(op)
            {
            case Op::BAND:
                return Value::integer(x & y);
            case Op::BOR:
                return Value::integer(x | y);
            case Op::BXOR:
                return Value::integer(x ^ y);
            case Op::SHL:
                return Value::integer(shiftLeft(x, y));
            case Op::SHR:
                return Value::integer(shiftLeft(x, wrapSub(0, y)));
            default:
                return Value::integer(~x);
            }
        }
        return tryBinTM(a, b, arithEvent(op), ea, eb);
    }
    if(a.isNumber() && b.isNumber())
    {
        if(a.isInt() && b.isInt() && op != Op::DIV && op != Op::POW)
        {
            const int64_t x = a.i();
            const int64_t y = b.i();
            switch(op)
            {
            case Op::ADD:
                return Value::integer(wrapAdd(x, y));
            case Op::SUB:
                return Value::integer(wrapSub(x, y));
            case Op::MUL:
                return Value::integer(wrapMul(x, y));
            case Op::IDIV:
                if(y == 0)
                {
                    runError("attempt to divide by zero");
                }
                return Value::integer(intFloorDiv(x, y));
            case Op::MOD:
                if(y == 0)
                {
                    runError("attempt to perform 'n%0'");
                }
                return Value::integer(intMod(x, y));
            case Op::NEG:
                return Value::integer(wrapSub(0, x));
            default:
                break;
            }
        }
        const double x = a.num();
        const double y = b.num();
        switch(op)
        {
        case Op::ADD:
            return Value::number(x + y);
        case Op::SUB:
            return Value::number(x - y);
        case Op::MUL:
            return Value::number(x * y);
        case Op::DIV:
            return Value::number(x / y);
        case Op::POW:
            return Value::number(y == 2 ? x * x : std::pow(x, y));
        case Op::IDIV:
            return Value::number(std::floor(x / y));
        case Op::MOD:
            return Value::number(floatMod(x, y));
        case Op::NEG:
            return Value::number(-x);
        default:
            break;
        }
    }
    return tryBinTM(a, b, arithEvent(op), ea, eb);
}

Value State::unary(Op op, const Value& a, const Expr* ea)
{
    switch(op)
    {
    case Op::NOT:
        return Value::boolean(!a.truthy());
    case Op::LEN:
        return length(a, ea);
    case Op::NEG:
        if(a.isInt())
        {
            return Value::integer(wrapSub(0, a.i()));
        }
        if(a.isFloat())
        {
            return Value::number(-a.n());
        }
        return tryBinTM(a, a, Event::UNM, ea, ea);
    default:
    {
        int64_t x = 0;
        if(a.isNumber() && valueToInt(a, x))
        {
            return Value::integer(~x);
        }
        return tryBinTM(a, a, Event::BNOT, ea, ea);
    }
    }
}

Value State::length(const Value& v, const Expr* name)
{
    if(v.isStr())
    {
        return Value::integer(static_cast<int64_t>(v.str()->len));
    }
    const Value tm = metaField(v, Event::LEN);
    if(!tm.isNil())
    {
        return callMeta(tm, v, v, Event::LEN);
    }
    if(v.isTable())
    {
        return Value::integer(v.table()->border());
    }
    typeError(v, "get length of", name);
}

Value State::concat(std::vector<Value>& vals, const std::vector<Expr*>* names)
{
    const auto nameAt = [&](size_t i) -> const Expr* {
        return names != nullptr && i < names->size() ? (*names)[i] : nullptr;
    };
    const auto strable = [](const Value& v) { return v.isStr() || v.isNumber(); };
    size_t total = vals.size();
    while(total > 1)
    {
        Value& a = vals[total - 2];
        Value& b = vals[total - 1];
        size_t n = 2;
        if(!strable(a) || !strable(b))
        {
            Value tm = metaField(a, Event::CONCAT);
            if(tm.isNil())
            {
                tm = metaField(b, Event::CONCAT);
            }
            if(tm.isNil())
            {
                const bool firstOk = strable(a);
                typeError(firstOk ? b : a, "concatenate", nameAt(firstOk ? total - 1 : total - 2));
            }
            a = callMeta(tm, a, b, Event::CONCAT);
        }
        else
        {
            if(b.isNumber())
            {
                b = newString(numberText(b));
            }
            if(b.str()->len == 0)
            {
                if(a.isNumber())
                {
                    a = newString(numberText(a));
                }
            }
            else if(a.isStr() && a.str()->len == 0)
            {
                a = b;
            }
            else
            {
                // as many string operands as possible, at once
                std::string s;
                for(n = 1; n < total && strable(vals[total - n - 1]); ++n)
                {
                }
                // Operands may share one string, so the result can be far larger than the budget holds: the
                // budgeted allocation fails before any of a too-large result is built.
                size_t length = 0;
                for(size_t i = total - n; i < total; ++i)
                {
                    length += vals[i].isNumber() ? numberText(vals[i]).size() : vals[i].str()->len;
                }
                allocCheck(length);
                s.reserve(length);
                for(size_t i = total - n; i < total; ++i)
                {
                    if(vals[i].isNumber())
                    {
                        s += numberText(vals[i]);
                    }
                    else
                    {
                        s += vals[i].str()->view();
                    }
                }
                vals[total - n] = newString(s);
            }
        }
        total -= n - 1;
    }
    return vals[0];
}

std::string State::toStringBasic(const Value& v) const
{
    std::array<char, 64> buf{};
    switch(v.kind())
    {
    case Kind::NIL:
        return "nil";
    case Kind::BOOLEAN:
        return v.truthy() ? "true" : "false";
    case Kind::NUMBER:
        return numberText(v);
    case Kind::STRING:
        return std::string(v.str()->view());
    default:
        std::snprintf(buf.data(), buf.size(), "%p", v.identity());
        return typeName(v) + ": " + buf.data();
    }
}

// ================================================================ evaluation

Value& State::slot(const Frame& f, const LocalVar* v)
{
    return stack[f.base + static_cast<size_t>(v->slot)];
}

Value State::readLocal(const Frame& f, const LocalVar* v)
{
    const Value& s = slot(f, v);
    return v->captured ? static_cast<Cell*>(s.obj())->v : s;
}

void State::declareLocal(const Frame& f, const LocalVar* v, Value val)
{
    if(v->captured)
    {
        Value c = Value::object(newCell(std::move(val)));
        slot(f, v) = std::move(c);
    }
    else
    {
        slot(f, v) = std::move(val);
    }
}

void State::assignLocal(const Frame& f, const LocalVar* v, Value val)
{
    if(v->captured)
    {
        static_cast<Cell*>(slot(f, v).obj())->v = std::move(val);
    }
    else
    {
        slot(f, v) = std::move(val);
    }
}

Value State::makeClosure(const Proto* p, Frame& f)
{
    Value c = newClosure(p, f.cl->chunk);
    Closure* cl = c.closure();
    for(const UpDesc& u : p->ups)
    {
        Cell* cell = u.fromLocal ? static_cast<Cell*>(slot(f, u.var).obj())
                                 : f.cl->up[static_cast<size_t>(u.index)];
        ++cell->refs;
        cl->up.push_back(cell);
    }
    return c;
}

Value State::makeTable(const Expr* e, Frame& f)
{
    const auto& items = *e->items;
    const bool lastMulti
        = !items.empty() && items.back().key == nullptr && items.back().val->multi();
    // the array part is sized for the positional items, as the reference implementation sizes it
    Value tv = newTable();
    Table* t = tv.table();
    t->arr.resize(static_cast<size_t>(e->npositional - (lastMulti ? 1 : 0)));
    std::vector<Value> pending;
    size_t stored = 0;
    const auto flush = [&] {
        if(t->arr.size() < stored + pending.size())
        {
            t->arr.resize(stored + pending.size());
        }
        for(Value& v : pending)
        {
            t->arr[stored++] = std::move(v);
        }
        pending.clear();
    };
    for(size_t i = 0; i < items.size(); ++i)
    {
        const TableItem& it = items[i];
        if(pending.size() == static_cast<size_t>(FLUSH))
        {
            flush();
        }
        if(it.key != nullptr)
        {
            const Value k = eval(it.key, f);
            const Value v = eval(it.val, f);
            setLine(f, it.line);
            rawSet(t, k, v);
        }
        else if(lastMulti && i + 1 == items.size())
        {
            const size_t top0 = stack.size();
            const int n = evalMulti(it.val, f);
            for(int j = 0; j < n; ++j)
            {
                pending.push_back(std::move(stack[top0 + static_cast<size_t>(j)]));
            }
            stack.resize(top0);
        }
        else
        {
            pending.push_back(eval(it.val, f));
        }
    }
    flush();
    t->migrate();
    return tv;
}

void State::pushArgs(const std::vector<Expr*>& args, Frame& f)
{
    for(size_t i = 0; i < args.size(); ++i)
    {
        if(i + 1 == args.size() && args[i]->multi())
        {
            evalMulti(args[i], f);
        }
        else
        {
            Value v = eval(args[i], f);
            stack.push_back(std::move(v));
        }
    }
}

// Bounds the native recursion of eval/evalMulti (MAX_EVAL_DEPTH) so a long left-deep chain fails with a jkl
// error instead of overflowing the host stack.
struct EvalDepth
{
    State& s;
    // A nested block: it recurses through exec/execStat as an expression does through eval.
    explicit EvalDepth(State& st)
        : s(st)
    {
        if(++s._evalDepth >= MAX_EVAL_DEPTH)
        {
            --s._evalDepth;
            s.runError("C stack overflow");
        }
    }
    EvalDepth(State& st, const State::Frame& f, const Expr* e)
        : s(st)
    {
        if(++s._evalDepth >= MAX_EVAL_DEPTH)
        {
            --s._evalDepth;
            if(e->line > 0)
            {
                s.setLine(f, e->line);
            }
            s.runError("C stack overflow");
        }
    }
    ~EvalDepth()
    {
        --s._evalDepth;
    }
    EvalDepth(const EvalDepth&) = delete;
    EvalDepth& operator=(const EvalDepth&) = delete;
};

int State::evalCall(const Expr* e, Frame& f)
{
    const size_t fi = stack.size();
    CallSite site;
    if(e->k == EK::METHOD)
    {
        Value o = eval(e->a, f);
        setLine(f, e->selfLine);
        Value m = index(o, e->sval, e->a);
        stack.push_back(std::move(m));
        stack.push_back(std::move(o));
        site.what = "method";
        site.name = std::string(e->sval.str()->view());
    }
    else
    {
        Value fn = eval(e->a, f);
        stack.push_back(std::move(fn));
        exprName(e->a, site.what, site.name);
    }
    pushArgs(e->args, f);
    setLine(f, e->line);
    call(fi, MULTRET, &site, false);
    return static_cast<int>(stack.size() - fi);
}

int State::evalMulti(const Expr* e, Frame& f)
{
    const EvalDepth depth(*this, f, e);
    switch(e->k)
    {
    case EK::CALL:
    case EK::METHOD:
        step();
        return evalCall(e, f);
    case EK::VARARG:
    {
        step();
        const SVec<Value>& va = cis[f.ci].varargs;
        const size_t n = va.size();
        chargeSteps(n); // one step per value expanded
        for(size_t i = 0; i < n; ++i)
        {
            stack.push_back(cis[f.ci].varargs[i]);
        }
        return static_cast<int>(n);
    }
    default:
    {
        Value v = eval(e, f);
        stack.push_back(std::move(v));
        return 1;
    }
    }
}

bool State::compare(Op op, const Value& a, const Value& b)
{
    switch(op)
    {
    case Op::EQ:
        return equal(a, b);
    case Op::NE:
        return !equal(a, b);
    case Op::LT:
        return lessThan(a, b);
    case Op::LE:
        return lessEqual(a, b);
    case Op::GT:
        return lessThan(b, a);
    default:
        return lessEqual(b, a);
    }
}

Value State::eval(const Expr* e, Frame& f)
{
    const EvalDepth depth(*this, f, e);
    // Steps count the operations a Lua compiler emits instructions for (not reads of locals, upvalues and
    // constants), so the budget is not tighter than the reference implementation's instruction count.
    if(e->k >= EK::FUNC && e->k != EK::LOCAL && e->k != EK::UPVAL && e->k != EK::PAREN)
    {
        step();
    }
    switch(e->k)
    {
    case EK::NIL:
        return {};
    case EK::TRUE:
        return Value::boolean(true);
    case EK::FALSE:
        return Value::boolean(false);
    case EK::INT:
        return Value::integer(e->ival);
    case EK::FLT:
        return Value::number(e->fval);
    case EK::STR:
        return e->sval;
    case EK::VARARG:
    {
        const SVec<Value>& va = cis[f.ci].varargs;
        return va.empty() ? Value() : va[0];
    }
    case EK::FUNC:
        return makeClosure(e->fn, f);
    case EK::TABLE:
        return makeTable(e, f);
    case EK::ARITH:
    {
        const Value a = eval(e->a, f);
        const Value b = eval(e->b, f);
        setLine(f, e->line);
        return arith(e->op, a, b, e->a, e->b);
    }
    case EK::CMP:
    {
        const Value a = eval(e->a, f);
        const Value b = eval(e->b, f);
        setLine(f, e->line);
        return Value::boolean(compare(e->op, a, b));
    }
    case EK::AND:
    {
        const Value a = eval(e->a, f);
        return a.truthy() ? eval(e->b, f) : a;
    }
    case EK::OR:
    {
        const Value a = eval(e->a, f);
        return a.truthy() ? a : eval(e->b, f);
    }
    case EK::UNARY:
    {
        const Value a = eval(e->a, f);
        setLine(f, e->line);
        return unary(e->op, a, e->a);
    }
    case EK::CONCAT:
    {
        std::vector<Value> vals;
        vals.reserve(e->args.size());
        for(const Expr* x : e->args)
        {
            vals.push_back(eval(x, f));
        }
        setLine(f, e->line);
        return concat(vals, &e->args);
    }
    case EK::LOCAL:
        return readLocal(f, e->var);
    case EK::UPVAL:
        return f.cl->up[static_cast<size_t>(e->up)]->v;
    case EK::INDEX:
    {
        const Value o = eval(e->a, f);
        const Value k = eval(e->b, f);
        setLine(f, e->line);
        return index(o, k, e->a);
    }
    case EK::CALL:
    case EK::METHOD:
    {
        const size_t top0 = stack.size();
        const int n = evalCall(e, f);
        Value v = n > 0 ? std::move(stack[top0]) : Value();
        stack.resize(top0);
        return v;
    }
    case EK::PAREN:
        return eval(e->a, f);
    }
    return {};
}

State::Flow State::exec(const Block* b, Frame& f)
{
    // Counted with the expression depth (MAX_EVAL_DEPTH): blocks nested in a function, times the calls nesting it,
    // are native recursion the parser's nesting limit and the call-depth limit bound only one each.
    const EvalDepth depth(*this);
    for(const Stat* s : b->stats)
    {
        const Flow fl = execStat(s, f);
        if(fl != Flow::NORMAL)
        {
            return fl;
        }
    }
    return Flow::NORMAL;
}

void State::execAssign(const Stat* s, Frame& f)
{
    const size_t n = s->lhs.size();
    std::vector<Value> objs(n);
    std::vector<Value> keys(n);
    for(size_t i = 0; i < n; ++i)
    {
        const Expr* t = s->lhs[i];
        if(t->k == EK::INDEX)
        {
            objs[i] = eval(t->a, f);
            keys[i] = eval(t->b, f);
        }
    }
    const size_t top0 = stack.size();
    pushAdjusted(s->exprs, n, f);
    setLine(f, s->line);
    for(size_t i = n; i-- > 0;)
    {
        const Expr* t = s->lhs[i];
        Value v = stack[top0 + i];
        switch(t->k)
        {
        case EK::LOCAL:
            assignLocal(f, t->var, std::move(v));
            break;
        case EK::UPVAL:
            f.cl->up[static_cast<size_t>(t->up)]->v = std::move(v);
            break;
        default:
            setIndex(objs[i], keys[i], v, t->a);
            break;
        }
    }
    stack.resize(top0);
}

void State::pushAdjusted(const std::vector<Expr*>& exprs, size_t want, Frame& f)
{
    const size_t top0 = stack.size();
    for(size_t i = 0; i < exprs.size(); ++i)
    {
        if(i + 1 == exprs.size() && exprs[i]->multi())
        {
            evalMulti(exprs[i], f);
        }
        else
        {
            Value v = eval(exprs[i], f);
            stack.push_back(std::move(v));
        }
    }
    stack.resize(top0 + want);
}

State::Flow State::execNumFor(const Stat* s, Frame& f)
{
    const Value init = eval(s->exprs[0], f);
    const Value limit = eval(s->exprs[1], f);
    const Value stepv = s->exprs.size() > 2 ? eval(s->exprs[2], f) : Value::integer(1);
    setLine(f, s->line2);
    const LocalVar* var = s->vars[0];
    const auto forError = [&](const Value& o, const char* what) {
        runError(std::string("bad 'for' ") + what + " (number expected, got " + typeName(o) + ")");
    };
    if(init.isInt() && stepv.isInt())
    {
        const int64_t i0 = init.i();
        const int64_t st = stepv.i();
        if(st == 0)
        {
            runError("'for' step is zero");
        }
        int64_t lim = 0;
        if(!valueToInt(limit, lim, st < 0 ? F2I::CEIL : F2I::FLOOR))
        {
            Value fl;
            if(!valueToNumber(limit, fl))
            {
                forError(limit, "limit");
            }
            if(0 < fl.num())
            {
                if(st < 0)
                {
                    return Flow::NORMAL;
                }
                lim = std::numeric_limits<int64_t>::max();
            }
            else
            {
                if(st > 0)
                {
                    return Flow::NORMAL;
                }
                lim = std::numeric_limits<int64_t>::min();
            }
        }
        if(st > 0 ? i0 > lim : i0 < lim)
        {
            return Flow::NORMAL;
        }
        uint64_t count = 0;
        if(st > 0)
        {
            count = static_cast<uint64_t>(lim) - static_cast<uint64_t>(i0);
            if(st != 1)
            {
                count /= static_cast<uint64_t>(st);
            }
        }
        else
        {
            count = static_cast<uint64_t>(i0) - static_cast<uint64_t>(lim);
            count /= static_cast<uint64_t>(-(st + 1)) + 1U;
        }
        int64_t i = i0;
        for(;;)
        {
            declareLocal(f, var, Value::integer(i));
            const Flow fl = exec(s->blocks[0], f);
            if(fl == Flow::BREAK)
            {
                break;
            }
            if(fl != Flow::NORMAL)
            {
                return fl;
            }
            step();
            if(count-- == 0)
            {
                break;
            }
            i = wrapAdd(i, st);
        }
        return Flow::NORMAL;
    }
    Value fl;
    Value fs;
    Value fi;
    if(!valueToNumber(limit, fl))
    {
        forError(limit, "limit");
    }
    if(!valueToNumber(stepv, fs))
    {
        forError(stepv, "step");
    }
    if(!valueToNumber(init, fi))
    {
        forError(init, "initial value");
    }
    const double lim = fl.num();
    const double st = fs.num();
    double i = fi.num();
    if(st == 0)
    {
        runError("'for' step is zero");
    }
    // The loop is skipped when the limit is past the start, and continues while the index has not passed the
    // limit (with a NaN limit or step these are not complements: the body runs once).
    if(0 < st ? lim < i : i < lim)
    {
        return Flow::NORMAL;
    }
    for(;;)
    {
        declareLocal(f, var, Value::number(i));
        const Flow r = exec(s->blocks[0], f);
        if(r == Flow::BREAK)
        {
            break;
        }
        if(r != Flow::NORMAL)
        {
            return r;
        }
        step();
        i += st;
        if(!(0 < st ? i <= lim : lim <= i))
        {
            break;
        }
    }
    return Flow::NORMAL;
}

State::Flow State::execGenFor(const Stat* s, Frame& f)
{
    const size_t top0 = stack.size();
    pushAdjusted(s->exprs, 3, f);
    const Value fn = stack[top0];
    const Value st = stack[top0 + 1];
    Value ctl = stack[top0 + 2];
    stack.resize(top0);
    const size_t nv = s->vars.size();
    CallSite site;
    site.what = "for iterator";
    site.name = "for iterator";
    for(;;)
    {
        setLine(f, s->line);
        stack.push_back(fn);
        stack.push_back(st);
        stack.push_back(ctl);
        call(top0, static_cast<int>(nv), &site, true);
        if(stack[top0].isNil())
        {
            stack.resize(top0);
            break;
        }
        ctl = stack[top0];
        for(size_t i = 0; i < nv; ++i)
        {
            declareLocal(f, s->vars[i], std::move(stack[top0 + i]));
        }
        stack.resize(top0);
        const Flow r = exec(s->blocks[0], f);
        if(r == Flow::BREAK)
        {
            break;
        }
        if(r != Flow::NORMAL)
        {
            return r;
        }
    }
    return Flow::NORMAL;
}

State::Flow State::execStat(const Stat* s, Frame& f)
{
    step();
    switch(s->k)
    {
    case SK::LOCAL:
    {
        const size_t top0 = stack.size();
        pushAdjusted(s->exprs, s->vars.size(), f);
        for(size_t i = 0; i < s->vars.size(); ++i)
        {
            declareLocal(f, s->vars[i], std::move(stack[top0 + i]));
        }
        stack.resize(top0);
        return Flow::NORMAL;
    }
    case SK::ASSIGN:
        execAssign(s, f);
        return Flow::NORMAL;
    case SK::CALL:
    {
        const size_t top0 = stack.size();
        evalCall(s->exprs[0], f);
        stack.resize(top0);
        return Flow::NORMAL;
    }
    case SK::DO:
        return exec(s->blocks[0], f);
    case SK::WHILE:
        for(;;)
        {
            if(!eval(s->cond, f).truthy())
            {
                break;
            }
            const Flow r = exec(s->blocks[0], f);
            if(r == Flow::BREAK)
            {
                break;
            }
            if(r != Flow::NORMAL)
            {
                return r;
            }
            setLine(f, s->line2);
            step();
        }
        return Flow::NORMAL;
    case SK::REPEAT:
        for(;;)
        {
            const Flow r = exec(s->blocks[0], f);
            if(r == Flow::BREAK)
            {
                break;
            }
            if(r != Flow::NORMAL)
            {
                return r;
            }
            if(eval(s->cond, f).truthy())
            {
                break;
            }
            setLine(f, s->line2);
            step();
        }
        return Flow::NORMAL;
    case SK::IF:
        for(size_t i = 0; i < s->exprs.size(); ++i)
        {
            if(eval(s->exprs[i], f).truthy())
            {
                return exec(s->blocks[i], f);
            }
        }
        if(s->blocks.size() > s->exprs.size())
        {
            return exec(s->blocks.back(), f);
        }
        return Flow::NORMAL;
    case SK::NUMFOR:
        return execNumFor(s, f);
    case SK::GENFOR:
        return execGenFor(s, f);
    case SK::LOCALFUNC:
    {
        declareLocal(f, s->vars[0], Value());
        Value c = makeClosure(s->exprs[0]->fn, f);
        assignLocal(f, s->vars[0], std::move(c));
        return Flow::NORMAL;
    }
    case SK::RETURN:
    {
        const size_t top0 = stack.size();
        if(s->tail)
        {
            const Expr* e = s->exprs[0];
            CallSite site;
            if(e->k == EK::METHOD)
            {
                Value o = eval(e->a, f);
                setLine(f, e->selfLine);
                Value m = index(o, e->sval, e->a);
                stack.push_back(std::move(m));
                stack.push_back(std::move(o));
                site.what = "method";
                site.name = std::string(e->sval.str()->view());
            }
            else
            {
                Value fn = eval(e->a, f);
                stack.push_back(std::move(fn));
                exprName(e->a, site.what, site.name);
            }
            pushArgs(e->args, f);
            setLine(f, e->line);
            _tailSite = std::move(site);
            _retFirst = top0;
            return Flow::TAIL;
        }
        pushArgs(s->exprs, f);
        _retFirst = top0;
        return Flow::RETURN;
    }
    case SK::BREAK:
        return Flow::BREAK;
    }
    return Flow::NORMAL;
}

// ================================================================ debug

bool State::frameAt(int level, size_t& ciIndex) const
{
    if(level < 0 || static_cast<size_t>(level) + 1 >= cis.size())
    {
        return false;
    }
    ciIndex = cis.size() - 1 - static_cast<size_t>(level);
    return true;
}

State::FrameInfo State::functionInfo(const Value& f)
{
    FrameInfo fi;
    if(f.tag() == Tag::CLOSURE)
    {
        const Proto* p = f.closure()->proto;
        fi.source = p->source;
        fi.shortSrc = p->shortSrc;
        fi.lineDefined = p->lineDefined;
        fi.lastLineDefined = p->lastLineDefined;
        fi.what = p->lineDefined == 0 ? "main" : "jkl";
    }
    return fi;
}

State::FrameInfo State::frameInfo(size_t ciIndex) const
{
    const CallInfo& c = cis[ciIndex];
    FrameInfo fi = functionInfo(c.func);
    if(c.isLua)
    {
        fi.currentLine = c.line;
    }
    fi.tail = c.tail;
    if(!c.tail && c.site.what != nullptr)
    {
        fi.namewhat = c.site.what;
        fi.name = c.site.name;
        fi.hasName = true;
    }
    return fi;
}

std::string State::globalFuncName(const Value& f) const
{
    if(!loaded.isTable())
    {
        return "";
    }
    Value k;
    Value v;
    Value key;
    const Table* lt = loaded.table();
    while(lt->next(key, k, v))
    {
        key = k;
        if(!k.isStr())
        {
            continue;
        }
        if(rawEqual(v, f))
        {
            return std::string(k.str()->view());
        }
        if(v.isTable())
        {
            Value k2;
            Value v2;
            Value key2;
            while(v.table()->next(key2, k2, v2))
            {
                key2 = k2;
                if(k2.isStr() && rawEqual(v2, f))
                {
                    std::string name
                        = std::string(k.str()->view()) + "." + std::string(k2.str()->view());
                    if(name.starts_with("_G."))
                    {
                        name = name.substr(3);
                    }
                    return name;
                }
            }
        }
    }
    return "";
}

std::string State::traceback(const std::string* msg, int level)
{
    constexpr int LEVELS1 = 10;
    constexpr int LEVELS2 = 11;
    int last = 0;
    size_t idx = 0;
    while(frameAt(last + 1, idx))
    {
        ++last;
    }
    if(!frameAt(0, idx))
    {
        last = 0;
    }
    int limit2show = (last - level > LEVELS1 + LEVELS2) ? LEVELS1 : -1;
    std::string out;
    if(msg != nullptr)
    {
        out = *msg + "\n";
    }
    out += "stack traceback:";
    while(frameAt(level++, idx))
    {
        if(limit2show-- == 0)
        {
            const int n = last - level - LEVELS2 + 1;
            out += "\n\t...\t(skipping " + std::to_string(n) + " levels)";
            level += n;
            continue;
        }
        const FrameInfo fi = frameInfo(idx);
        if(fi.currentLine <= 0)
        {
            out += "\n\t" + fi.shortSrc + ": in ";
        }
        else
        {
            out += "\n\t" + fi.shortSrc + ":" + std::to_string(fi.currentLine) + ": in ";
        }
        const std::string g = globalFuncName(cis[idx].func);
        if(!g.empty())
        {
            out += "function '" + g + "'";
        }
        else if(fi.hasName)
        {
            out += std::string(fi.namewhat) + " '" + fi.name + "'";
        }
        else if(fi.what[0] == 'm')
        {
            out += "main chunk";
        }
        else if(fi.what[0] != 'C')
        {
            out += "function <" + fi.shortSrc + ":" + std::to_string(fi.lineDefined) + ">";
        }
        else
        {
            out += '?';
        }
        if(fi.tail)
        {
            out += "\n\t(...tail calls...)";
        }
    }
    return out;
}

} // namespace jitkc::jkl
