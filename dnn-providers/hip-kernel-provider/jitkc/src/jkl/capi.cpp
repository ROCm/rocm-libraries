// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The jkl embedding API (api.h) over the interpreter state.
#include "jkl/api.h"

#include "jkl/interp.h"
#include "jkl/number.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>

using jitkc::jkl::Kind;
using jitkc::jkl::State;
using jitkc::jkl::Tag;
using jitkc::jkl::Value;

namespace
{

// The value at an index of the running function's frame (a "none" index reads as nil).
Value* slotAt(State* l, int idx)
{
    thread_local Value s_none; // compiles run on several threads
    if(idx == JKL_REGISTRYINDEX)
    {
        return &l->registry;
    }
    if(idx > 0)
    {
        const size_t i = l->ci().base + static_cast<size_t>(idx) - 1;
        if(i >= l->stack.size())
        {
            s_none = Value();
            return &s_none;
        }
        return &l->stack[i];
    }
    return &l->stack[l->stack.size() - static_cast<size_t>(-idx)];
}

Value& at(State* l, int idx)
{
    return *slotAt(l, idx);
}

bool isNone(State* l, int idx)
{
    return idx > 0 && l->ci().base + static_cast<size_t>(idx) - 1 >= l->stack.size();
}

void push(State* l, Value v)
{
    l->stack.push_back(std::move(v));
}

int typeOf(const Value& v)
{
    return static_cast<int>(v.kind());
}

jitkc::jkl::Op arithOp(int op)
{
    using jitkc::jkl::Op;
    switch(op)
    {
    case JKL_OPADD:
        return Op::ADD;
    case JKL_OPSUB:
        return Op::SUB;
    case JKL_OPMUL:
        return Op::MUL;
    case JKL_OPMOD:
        return Op::MOD;
    case JKL_OPPOW:
        return Op::POW;
    case JKL_OPDIV:
        return Op::DIV;
    case JKL_OPIDIV:
        return Op::IDIV;
    case JKL_OPBAND:
        return Op::BAND;
    case JKL_OPBOR:
        return Op::BOR;
    case JKL_OPBXOR:
        return Op::BXOR;
    case JKL_OPSHL:
        return Op::SHL;
    case JKL_OPSHR:
        return Op::SHR;
    case JKL_OPUNM:
        return Op::NEG;
    default:
        return Op::BNOT;
    }
}

} // namespace

// NOLINTBEGIN(readability-identifier-naming)

// ================================================================ state

jkl_State* jkl_newstate(jkl_Alloc f, void* ud)
{
    try
    {
        return new State(f, ud);
    }
    catch(...)
    {
        return nullptr;
    }
}

void jkl_close(jkl_State* l)
{
    delete l;
}

jkl_Alloc jkl_getallocf(jkl_State* l, void** ud)
{
    if(ud != nullptr)
    {
        *ud = l->allocUd();
    }
    return l->allocFn();
}

namespace
{
// The state calls this every `count` steps; it calls the API's hook with a count event.
void hookTrampoline(State* s, void* /*ar*/)
{
    jkl_Debug ar;
    ar.event = JKL_HOOKCOUNT;
    reinterpret_cast<jkl_Hook>(s->hookTarget())(s, &ar);
}
} // namespace

void jkl_sethook(jkl_State* l, jkl_Hook f, int eventMask, int instructions)
{
    if(f == nullptr || (eventMask & JKL_MASKCOUNT) == 0 || instructions <= 0)
    {
        l->setHook(nullptr, 0);
        return;
    }
    l->setHookTarget(reinterpret_cast<State::GenericFn>(f));
    l->setHook(&hookTrampoline, instructions);
}

void jkl_step(jkl_State* l)
{
    l->chargeStep();
}

// ================================================================ stack

int jkl_absindex(jkl_State* l, int idx)
{
    if(idx > 0 || idx <= JKL_REGISTRYINDEX)
    {
        return idx;
    }
    return static_cast<int>(l->stack.size() - l->ci().base) + idx + 1;
}

int jkl_gettop(jkl_State* l)
{
    return static_cast<int>(l->stack.size() - l->ci().base);
}

void jkl_settop(jkl_State* l, int idx)
{
    if(idx >= 0)
    {
        l->stack.resize(l->ci().base + static_cast<size_t>(idx));
    }
    else
    {
        l->stack.resize(l->stack.size() + static_cast<size_t>(idx) + 1);
    }
}

void jkl_pushvalue(jkl_State* l, int idx)
{
    Value v = at(l, idx);
    push(l, std::move(v));
}

void jkl_rotate(jkl_State* l, int idx, int n)
{
    const size_t first = l->ci().base + static_cast<size_t>(jkl_absindex(l, idx)) - 1;
    const size_t end = l->stack.size();
    const size_t len = end - first;
    if(len == 0)
    {
        return;
    }
    const size_t k = n >= 0 ? static_cast<size_t>(n) % len : len - (static_cast<size_t>(-n) % len);
    std::rotate(l->stack.begin() + static_cast<std::ptrdiff_t>(first),
                l->stack.begin() + static_cast<std::ptrdiff_t>(end - (k % len)),
                l->stack.end());
}

void jkl_copy(jkl_State* l, int from, int to)
{
    Value v = at(l, from);
    at(l, to) = std::move(v);
}

int jkl_checkstack(jkl_State* l, int n)
{
    return l->stack.size() + static_cast<size_t>(n) <= jitkc::jkl::MAX_STACK ? 1 : 0;
}

void jkl_insert(jkl_State* l, int idx)
{
    jkl_rotate(l, idx, 1);
}

void jkl_remove(jkl_State* l, int idx)
{
    jkl_rotate(l, idx, -1);
    jkl_pop(l, 1);
}

void jkl_replace(jkl_State* l, int idx)
{
    jkl_copy(l, -1, idx);
    jkl_pop(l, 1);
}

// ================================================================ access

int jkl_type(jkl_State* l, int idx)
{
    if(isNone(l, idx))
    {
        return JKL_TNONE;
    }
    return typeOf(at(l, idx));
}

const char* jkl_typename(jkl_State* /*l*/, int tp)
{
    return State::kindName(static_cast<Kind>(tp));
}

int jkl_isnumber(jkl_State* l, int idx)
{
    Value n;
    return jitkc::jkl::valueToNumber(at(l, idx), n) ? 1 : 0;
}

int jkl_isstring(jkl_State* l, int idx)
{
    const Value& v = at(l, idx);
    return (v.isStr() || v.isNumber()) ? 1 : 0;
}

int jkl_isinteger(jkl_State* l, int idx)
{
    return at(l, idx).isInt() ? 1 : 0;
}

int jkl_iscfunction(jkl_State* l, int idx)
{
    return at(l, idx).tag() == Tag::HOSTFN ? 1 : 0;
}

jkl_Number jkl_tonumberx(jkl_State* l, int idx, int* isnum)
{
    Value n;
    const bool ok = jitkc::jkl::valueToNumber(at(l, idx), n);
    if(isnum != nullptr)
    {
        *isnum = ok ? 1 : 0;
    }
    return ok ? n.num() : 0;
}

jkl_Integer jkl_tointegerx(jkl_State* l, int idx, int* isnum)
{
    int64_t i = 0;
    const bool ok = jitkc::jkl::valueToInt(at(l, idx), i);
    if(isnum != nullptr)
    {
        *isnum = ok ? 1 : 0;
    }
    return ok ? i : 0;
}

int jkl_toboolean(jkl_State* l, int idx)
{
    return at(l, idx).truthy() ? 1 : 0;
}

const char* jkl_tolstring(jkl_State* l, int idx, size_t* len)
{
    Value& v = at(l, idx);
    if(v.isNumber())
    {
        v = l->newString(jitkc::jkl::numberText(v)); // converted in place, as the API does
    }
    if(!v.isStr())
    {
        if(len != nullptr)
        {
            *len = 0;
        }
        return nullptr;
    }
    if(len != nullptr)
    {
        *len = v.str()->len;
    }
    return v.str()->data();
}

jkl_Unsigned jkl_rawlen(jkl_State* l, int idx)
{
    const Value& v = at(l, idx);
    switch(v.tag())
    {
    case Tag::STR:
        return v.str()->len;
    case Tag::TABLE:
        return static_cast<jkl_Unsigned>(v.table()->border());
    case Tag::USERDATA:
        return v.userdata()->size;
    default:
        return 0;
    }
}

void* jkl_touserdata(jkl_State* l, int idx)
{
    const Value& v = at(l, idx);
    if(v.tag() == Tag::USERDATA)
    {
        return v.userdata()->data();
    }
    if(v.tag() == Tag::LIGHT)
    {
        return v.p();
    }
    return nullptr;
}

const void* jkl_topointer(jkl_State* l, int idx)
{
    const Value& v = at(l, idx);
    if(v.tag() == Tag::USERDATA)
    {
        return v.userdata()->data();
    }
    if(v.isObj() || v.tag() == Tag::LIGHT || v.tag() == Tag::HOSTFN)
    {
        return v.identity();
    }
    return nullptr;
}

int jkl_rawequal(jkl_State* l, int a, int b)
{
    if(isNone(l, a) || isNone(l, b))
    {
        return 0;
    }
    return jitkc::jkl::rawEqual(at(l, a), at(l, b)) ? 1 : 0;
}

int jkl_compare(jkl_State* l, int a, int b, int op)
{
    if(isNone(l, a) || isNone(l, b))
    {
        return 0;
    }
    const Value x = at(l, a);
    const Value y = at(l, b);
    switch(op)
    {
    case JKL_OPEQ:
        return l->equal(x, y) ? 1 : 0;
    case JKL_OPLT:
        return l->lessThan(x, y) ? 1 : 0;
    default:
        return l->lessEqual(x, y) ? 1 : 0;
    }
}

void jkl_arith(jkl_State* l, int op)
{
    if(op == JKL_OPUNM || op == JKL_OPBNOT)
    {
        jkl_pushvalue(l, -1);
    }
    const Value a = at(l, -2);
    const Value b = at(l, -1);
    Value r = (op == JKL_OPUNM || op == JKL_OPBNOT) ? l->unaryOp(arithOp(op), a)
                                                    : l->arith(arithOp(op), a, b);
    jkl_pop(l, 2);
    push(l, std::move(r));
}

// ================================================================ push

void jkl_pushnil(jkl_State* l)
{
    push(l, Value());
}

void jkl_pushnumber(jkl_State* l, jkl_Number n)
{
    push(l, Value::number(n));
}

void jkl_pushinteger(jkl_State* l, jkl_Integer n)
{
    push(l, Value::integer(n));
}

const char* jkl_pushlstring(jkl_State* l, const char* s, size_t len)
{
    push(l, l->newString(std::string_view(s, len)));
    return l->stack.back().str()->data();
}

const char* jkl_pushstring(jkl_State* l, const char* s)
{
    if(s == nullptr)
    {
        jkl_pushnil(l);
        return nullptr;
    }
    return jkl_pushlstring(l, s, std::strlen(s));
}

const char* jkl_pushvfstring(jkl_State* l, const char* fmt, va_list argp)
{
    std::string out;
    std::array<char, 64> buf{};
    for(const char* p = fmt; *p != '\0'; ++p)
    {
        if(*p != '%')
        {
            out += *p;
            continue;
        }
        ++p;
        switch(*p)
        {
        case 's':
        {
            const char* s = va_arg(argp, const char*);
            out += s != nullptr ? s : "(null)";
            break;
        }
        case 'c':
            out += static_cast<char>(static_cast<unsigned char>(va_arg(argp, int)));
            break;
        case 'd':
            out += std::to_string(va_arg(argp, int));
            break;
        case 'I':
            out += std::to_string(static_cast<int64_t>(va_arg(argp, long long)));
            break;
        case 'f':
            out += jitkc::jkl::floatText(va_arg(argp, double));
            break;
        case 'p':
            std::snprintf(buf.data(), buf.size(), "%p", va_arg(argp, void*));
            out += buf.data();
            break;
        case 'U':
        {
            const unsigned long x = va_arg(argp, unsigned long);
            if(x < 0x80)
            {
                out += static_cast<char>(x);
            }
            else
            {
                std::array<char, 8> u{};
                int n = 0;
                unsigned long v = x;
                unsigned long mfb = 0x3f;
                do
                {
                    u[7 - n++] = static_cast<char>(0x80 | (v & 0x3f));
                    v >>= 6;
                    mfb >>= 1;
                } while(v > mfb);
                u[7 - n] = static_cast<char>((~mfb << 1) | v);
                ++n;
                out.append(u.data() + 8 - n, static_cast<size_t>(n));
            }
            break;
        }
        case '%':
            out += '%';
            break;
        default:
            l->runError(std::string("invalid option '%") + *p + "' to 'jkl_pushfstring'");
        }
    }
    return jkl_pushlstring(l, out.data(), out.size());
}

const char* jkl_pushfstring(jkl_State* l, const char* fmt, ...)
{
    va_list argp;
    va_start(argp, fmt);
    const char* r = jkl_pushvfstring(l, fmt, argp);
    va_end(argp);
    return r;
}

void jkl_pushcclosure(jkl_State* l, jkl_CFunction fn, int /*n*/)
{
    push(l, Value::hostFn(fn));
}

void jkl_pushboolean(jkl_State* l, int b)
{
    push(l, Value::boolean(b != 0));
}

void jkl_pushlightuserdata(jkl_State* l, void* p)
{
    push(l, Value::light(p));
}

void jkl_pushglobaltable(jkl_State* l)
{
    push(l, l->globals);
}

// ================================================================ get / set

int jkl_getglobal(jkl_State* l, const char* name)
{
    Value v = l->index(l->globals, l->newString(name));
    push(l, std::move(v));
    return typeOf(l->stack.back());
}

int jkl_gettable(jkl_State* l, int idx)
{
    const Value t = at(l, idx);
    const Value k = at(l, -1);
    Value v = l->index(t, k);
    at(l, -1) = std::move(v);
    return typeOf(l->stack.back());
}

int jkl_getfield(jkl_State* l, int idx, const char* k)
{
    const Value t = at(l, idx);
    Value v = l->index(t, l->newString(k));
    push(l, std::move(v));
    return typeOf(l->stack.back());
}

int jkl_geti(jkl_State* l, int idx, jkl_Integer n)
{
    const Value t = at(l, idx);
    Value v = l->index(t, Value::integer(n));
    push(l, std::move(v));
    return typeOf(l->stack.back());
}

int jkl_rawget(jkl_State* l, int idx)
{
    const Value t = at(l, idx);
    Value v = t.table()->get(at(l, -1));
    at(l, -1) = std::move(v);
    return typeOf(l->stack.back());
}

int jkl_rawgeti(jkl_State* l, int idx, jkl_Integer n)
{
    const Value t = at(l, idx);
    push(l, t.table()->getInt(n));
    return typeOf(l->stack.back());
}

void jkl_createtable(jkl_State* l, int narr, int /*nrec*/)
{
    Value t = l->newTable();
    if(narr > 0)
    {
        t.table()->arr.resize(static_cast<size_t>(narr));
    }
    push(l, std::move(t));
}

void* jkl_newuserdatauv(jkl_State* l, size_t size, int /*nuvalue*/)
{
    push(l, l->newUserdata(size));
    return l->stack.back().userdata()->data();
}

int jkl_getmetatable(jkl_State* l, int objindex)
{
    Value mt = l->getMetatable(at(l, objindex));
    if(mt.isNil())
    {
        return 0;
    }
    push(l, std::move(mt));
    return 1;
}

void jkl_setglobal(jkl_State* l, const char* name)
{
    const Value v = at(l, -1);
    l->setIndex(l->globals, l->newString(name), v);
    jkl_pop(l, 1);
}

void jkl_settable(jkl_State* l, int idx)
{
    const Value t = at(l, idx);
    const Value k = at(l, -2);
    const Value v = at(l, -1);
    l->setIndex(t, k, v);
    jkl_pop(l, 2);
}

void jkl_setfield(jkl_State* l, int idx, const char* k)
{
    const Value t = at(l, idx);
    const Value v = at(l, -1);
    l->setIndex(t, l->newString(k), v);
    jkl_pop(l, 1);
}

void jkl_seti(jkl_State* l, int idx, jkl_Integer n)
{
    const Value t = at(l, idx);
    const Value v = at(l, -1);
    l->setIndex(t, Value::integer(n), v);
    jkl_pop(l, 1);
}

void jkl_rawset(jkl_State* l, int idx)
{
    const Value t = at(l, idx);
    const Value k = at(l, -2);
    const Value v = at(l, -1);
    l->rawSet(t.table(), k, v);
    jkl_pop(l, 2);
}

void jkl_rawseti(jkl_State* l, int idx, jkl_Integer n)
{
    const Value t = at(l, idx);
    const Value v = at(l, -1);
    t.table()->set(Value::integer(n), v);
    jkl_pop(l, 1);
}

int jkl_setmetatable(jkl_State* l, int objindex)
{
    Value& o = at(l, objindex);
    const Value mt = at(l, -1);
    jitkc::jkl::Table* m = mt.isTable() ? mt.table() : nullptr;
    if(m != nullptr)
    {
        ++m->refs;
    }
    jitkc::jkl::Table** slot = nullptr;
    if(o.isTable())
    {
        slot = &o.table()->meta;
    }
    else if(o.tag() == Tag::USERDATA)
    {
        slot = &o.userdata()->meta;
    }
    if(slot != nullptr)
    {
        jitkc::jkl::Table* old = *slot;
        *slot = m;
        if(old != nullptr && --old->refs == 0)
        {
            jitkc::jkl::releaseObj(old);
        }
    }
    else if(o.isStr())
    {
        l->stringMeta = mt;
        if(m != nullptr)
        {
            --m->refs;
        }
    }
    else if(m != nullptr)
    {
        --m->refs;
    }
    jkl_pop(l, 1);
    return 1;
}

const char* jkl_setupvalue(jkl_State* l, int funcindex, int n)
{
    const Value f = at(l, funcindex);
    if(f.tag() != Tag::CLOSURE || n < 1 || static_cast<size_t>(n) > f.closure()->up.size())
    {
        return nullptr;
    }
    f.closure()->up[static_cast<size_t>(n) - 1]->v = at(l, -1);
    jkl_pop(l, 1);
    return f.closure()->proto->ups[static_cast<size_t>(n) - 1].name.c_str();
}

// ================================================================ calls, errors, misc

void jkl_call(jkl_State* l, int nargs, int nresults)
{
    l->call(l->stack.size() - static_cast<size_t>(nargs) - 1, nresults, nullptr, true);
}

int jkl_pcall(jkl_State* l, int nargs, int nresults, int msgh)
{
    size_t errfunc = State::NO_HANDLER;
    if(msgh != 0)
    {
        errfunc = l->ci().base + static_cast<size_t>(jkl_absindex(l, msgh)) - 1;
    }
    return l->pcall(l->stack.size() - static_cast<size_t>(nargs) - 1, nresults, errfunc);
}

int jkl_error(jkl_State* l)
{
    Value e = at(l, -1);
    l->throwValue(std::move(e));
}

int jkl_next(jkl_State* l, int idx)
{
    const Value t = at(l, idx);
    const Value key = at(l, -1);
    jkl_pop(l, 1);
    Value k;
    Value v;
    bool more = false;
    try
    {
        more = t.table()->next(key, k, v);
    }
    catch(const jitkc::jkl::LangError&)
    {
        l->runError("invalid key to 'next'");
    }
    if(!more)
    {
        return 0;
    }
    push(l, std::move(k));
    push(l, std::move(v));
    return 1;
}

void jkl_concat(jkl_State* l, int n)
{
    if(n == 0)
    {
        push(l, l->newString(""));
        return;
    }
    if(n == 1)
    {
        return;
    }
    std::vector<Value> vals(l->stack.end() - n, l->stack.end());
    Value r = l->concat(vals);
    jkl_pop(l, n);
    push(l, std::move(r));
}

void jkl_len(jkl_State* l, int idx)
{
    Value v = l->length(at(l, idx));
    push(l, std::move(v));
}

size_t jkl_stringtonumber(jkl_State* l, const char* s)
{
    Value v;
    if(!jitkc::jkl::textToNumber(s, v))
    {
        return 0;
    }
    push(l, std::move(v));
    return std::strlen(s) + 1;
}

int jkl_getstack(jkl_State* l, int level, jkl_Debug* ar)
{
    size_t i = 0;
    if(!l->frameAt(level, i))
    {
        return 0;
    }
    ar->i_ci = i;
    return 1;
}

int jkl_getinfo(jkl_State* l, const char* what, jkl_Debug* ar)
{
    State::FrameInfo fi;
    Value fn;
    if(*what == '>')
    {
        fn = at(l, -1);
        jkl_pop(l, 1);
        fi = State::functionInfo(fn);
        ++what;
    }
    else
    {
        fi = l->frameInfo(ar->i_ci);
        fn = l->cis[ar->i_ci].func;
    }
    for(const char* w = what; *w != '\0'; ++w)
    {
        switch(*w)
        {
        case 'S':
        {
            ar->source = fn.tag() == Tag::CLOSURE ? fn.closure()->proto->source.c_str() : "=[C]";
            ar->srclen = std::strlen(ar->source);
            ar->linedefined = fi.lineDefined;
            ar->lastlinedefined = fi.lastLineDefined;
            ar->what = fi.what;
            std::snprintf(ar->short_src, sizeof(ar->short_src), "%s", fi.shortSrc.c_str());
            break;
        }
        case 'l':
            ar->currentline = fi.currentLine;
            break;
        case 't':
            ar->istailcall = fi.tail ? 1 : 0;
            break;
        case 'n':
            if(*what != '>' && fi.hasName)
            {
                const jitkc::jkl::CallInfo& c = l->cis[ar->i_ci];
                ar->namewhat = c.site.what;
                ar->name = c.site.name.c_str();
            }
            else
            {
                ar->namewhat = "";
                ar->name = nullptr;
            }
            break;
        case 'f':
            push(l, fn);
            break;
        default:
            break;
        }
    }
    return 1;
}

// ================================================================ auxiliary library

int jklL_newmetatable(jkl_State* l, const char* tname)
{
    if(jklL_getmetatable(l, tname) != JKL_TNIL)
    {
        return 0;
    }
    jkl_pop(l, 1);
    jkl_createtable(l, 0, 2);
    jkl_pushstring(l, tname);
    jkl_setfield(l, -2, "__name");
    jkl_pushvalue(l, -1);
    jkl_setfield(l, JKL_REGISTRYINDEX, tname);
    return 1;
}

void jklL_setmetatable(jkl_State* l, const char* tname)
{
    jklL_getmetatable(l, tname);
    jkl_setmetatable(l, -2);
}

void* jklL_testudata(jkl_State* l, int ud, const char* tname)
{
    void* p = jkl_touserdata(l, ud);
    if(p == nullptr || at(l, ud).tag() != Tag::USERDATA)
    {
        return nullptr;
    }
    if(jkl_getmetatable(l, ud) == 0)
    {
        return nullptr;
    }
    jklL_getmetatable(l, tname);
    if(jkl_rawequal(l, -1, -2) == 0)
    {
        p = nullptr;
    }
    jkl_pop(l, 2);
    return p;
}

void* jklL_checkudata(jkl_State* l, int ud, const char* tname)
{
    void* p = jklL_testudata(l, ud, tname);
    if(p == nullptr)
    {
        jklL_typeerror(l, ud, tname);
    }
    return p;
}

int jklL_getmetafield(jkl_State* l, int obj, const char* e)
{
    if(jkl_getmetatable(l, obj) == 0)
    {
        return JKL_TNIL;
    }
    const Value mt = at(l, -1);
    jkl_pop(l, 1);
    Value v = mt.table()->get(l->newString(e));
    if(v.isNil())
    {
        return JKL_TNIL;
    }
    push(l, std::move(v));
    return jkl_type(l, -1);
}

int jklL_callmeta(jkl_State* l, int obj, const char* e)
{
    obj = jkl_absindex(l, obj);
    if(jklL_getmetafield(l, obj, e) == JKL_TNIL)
    {
        return 0;
    }
    jkl_pushvalue(l, obj);
    jkl_call(l, 1, 1);
    return 1;
}

const char* jklL_tolstring(jkl_State* l, int idx, size_t* len)
{
    idx = jkl_absindex(l, idx);
    if(jklL_callmeta(l, idx, "__tostring") != 0)
    {
        if(jkl_isstring(l, -1) == 0)
        {
            jklL_error(l, "'__tostring' must return a string");
        }
    }
    else
    {
        switch(jkl_type(l, idx))
        {
        case JKL_TNUMBER:
        case JKL_TSTRING:
        case JKL_TBOOLEAN:
        case JKL_TNIL:
        {
            const std::string s = l->toStringBasic(at(l, idx));
            jkl_pushlstring(l, s.data(), s.size());
            break;
        }
        default:
        {
            const int tt = jklL_getmetafield(l, idx, "__name");
            const std::string kind
                = tt == JKL_TSTRING ? jkl_tostring(l, -1) : jklL_typename(l, idx);
            std::array<char, 32> buf{};
            std::snprintf(buf.data(), buf.size(), "%p", jkl_topointer(l, idx));
            const std::string s = kind + ": " + buf.data();
            if(tt != JKL_TNIL)
            {
                jkl_pop(l, 1);
            }
            jkl_pushlstring(l, s.data(), s.size());
            break;
        }
        }
    }
    return jkl_tolstring(l, -1, len);
}

int jklL_argerror(jkl_State* l, int arg, const char* extramsg)
{
    jkl_Debug ar;
    if(jkl_getstack(l, 0, &ar) == 0)
    {
        return jklL_error(l, "bad argument #%d (%s)", arg, extramsg);
    }
    jkl_getinfo(l, "n", &ar);
    if(std::strcmp(ar.namewhat, "method") == 0)
    {
        --arg;
        if(arg == 0)
        {
            return jklL_error(l, "calling '%s' on bad self (%s)", ar.name, extramsg);
        }
    }
    std::string name;
    if(ar.name == nullptr)
    {
        name = l->globalFuncName(l->cis[ar.i_ci].func);
        if(name.empty())
        {
            name = "?";
        }
    }
    else
    {
        name = ar.name;
    }
    return jklL_error(l, "bad argument #%d to '%s' (%s)", arg, name.c_str(), extramsg);
}

int jklL_typeerror(jkl_State* l, int arg, const char* tname)
{
    std::string typearg;
    if(jklL_getmetafield(l, arg, "__name") == JKL_TSTRING)
    {
        typearg = jkl_tostring(l, -1);
    }
    else if(jkl_type(l, arg) == JKL_TLIGHTUSERDATA)
    {
        typearg = "light userdata";
    }
    else
    {
        typearg = jklL_typename(l, arg);
    }
    const std::string msg = std::string(tname) + " expected, got " + typearg;
    return jklL_argerror(l, arg, jkl_pushstring(l, msg.c_str()));
}

namespace
{
void tagError(jkl_State* l, int arg, int tag)
{
    jklL_typeerror(l, arg, jkl_typename(l, tag));
}
} // namespace

const char* jklL_checklstring(jkl_State* l, int arg, size_t* len)
{
    const char* s = jkl_tolstring(l, arg, len);
    if(s == nullptr)
    {
        tagError(l, arg, JKL_TSTRING);
    }
    return s;
}

const char* jklL_optlstring(jkl_State* l, int arg, const char* def, size_t* len)
{
    if(jkl_isnoneornil(l, arg))
    {
        if(len != nullptr)
        {
            *len = def != nullptr ? std::strlen(def) : 0;
        }
        return def;
    }
    return jklL_checklstring(l, arg, len);
}

jkl_Number jklL_checknumber(jkl_State* l, int arg)
{
    int isnum = 0;
    const jkl_Number d = jkl_tonumberx(l, arg, &isnum);
    if(isnum == 0)
    {
        tagError(l, arg, JKL_TNUMBER);
    }
    return d;
}

jkl_Number jklL_optnumber(jkl_State* l, int arg, jkl_Number def)
{
    return jkl_isnoneornil(l, arg) ? def : jklL_checknumber(l, arg);
}

jkl_Integer jklL_checkinteger(jkl_State* l, int arg)
{
    int isnum = 0;
    const jkl_Integer d = jkl_tointegerx(l, arg, &isnum);
    if(isnum == 0)
    {
        if(jkl_isnumber(l, arg) != 0)
        {
            jklL_argerror(l, arg, "number has no integer representation");
        }
        else
        {
            tagError(l, arg, JKL_TNUMBER);
        }
    }
    return d;
}

jkl_Integer jklL_optinteger(jkl_State* l, int arg, jkl_Integer def)
{
    return jkl_isnoneornil(l, arg) ? def : jklL_checkinteger(l, arg);
}

void jklL_checkstack(jkl_State* l, int sz, const char* msg)
{
    if(jkl_checkstack(l, sz) == 0)
    {
        if(msg != nullptr)
        {
            jklL_error(l, "stack overflow (%s)", msg);
        }
        jklL_error(l, "stack overflow");
    }
}

void jklL_checktype(jkl_State* l, int arg, int t)
{
    if(jkl_type(l, arg) != t)
    {
        tagError(l, arg, t);
    }
}

void jklL_checkany(jkl_State* l, int arg)
{
    if(jkl_type(l, arg) == JKL_TNONE)
    {
        jklL_argerror(l, arg, "value expected");
    }
}

void jklL_where(jkl_State* l, int lvl)
{
    const std::string w = l->where(lvl);
    jkl_pushlstring(l, w.data(), w.size());
}

int jklL_error(jkl_State* l, const char* fmt, ...)
{
    va_list argp;
    va_start(argp, fmt);
    jklL_where(l, 1);
    jkl_pushvfstring(l, fmt, argp);
    va_end(argp);
    jkl_concat(l, 2);
    return jkl_error(l);
}

jkl_Integer jklL_len(jkl_State* l, int idx)
{
    jkl_len(l, idx);
    int isnum = 0;
    const jkl_Integer n = jkl_tointegerx(l, -1, &isnum);
    if(isnum == 0)
    {
        jklL_error(l, "object length is not an integer");
    }
    jkl_pop(l, 1);
    return n;
}

void jklL_setfuncs(jkl_State* l, const jklL_Reg* regs, int /*nup*/)
{
    for(; regs->name != nullptr; ++regs)
    {
        if(regs->func == nullptr)
        {
            jkl_pushboolean(l, 0);
        }
        else
        {
            jkl_pushcfunction(l, regs->func);
        }
        jkl_setfield(l, -2, regs->name);
    }
}

void jklL_requiref(jkl_State* l, const char* modname, jkl_CFunction openf, int glb)
{
    push(l, l->loaded);
    jkl_getfield(l, -1, modname);
    if(jkl_toboolean(l, -1) == 0)
    {
        jkl_pop(l, 1);
        jkl_pushcfunction(l, openf);
        jkl_pushstring(l, modname);
        jkl_call(l, 1, 1);
        jkl_pushvalue(l, -1);
        jkl_setfield(l, -3, modname);
    }
    jkl_remove(l, -2);
    if(glb != 0)
    {
        jkl_pushvalue(l, -1);
        jkl_setglobal(l, modname);
    }
}

int jklL_loadbuffer(jkl_State* l, const char* buff, size_t sz, const char* name)
{
    return l->load(std::string_view(buff, sz), name != nullptr ? name : "?");
}

void jklL_traceback(jkl_State* l, jkl_State* l1, const char* msg, int level)
{
    std::string m;
    if(msg != nullptr)
    {
        m = msg;
    }
    const std::string t = l1->traceback(msg != nullptr ? &m : nullptr, level);
    jkl_pushlstring(l, t.data(), t.size());
}

// NOLINTEND(readability-identifier-naming)
