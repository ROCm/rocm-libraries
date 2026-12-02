// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The jkl embedding API (lua_api.h) over the interpreter state.
#include "jkl/lua_api.h"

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
    if(idx == LUA_REGISTRYINDEX)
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
    case LUA_OPADD:
        return Op::ADD;
    case LUA_OPSUB:
        return Op::SUB;
    case LUA_OPMUL:
        return Op::MUL;
    case LUA_OPMOD:
        return Op::MOD;
    case LUA_OPPOW:
        return Op::POW;
    case LUA_OPDIV:
        return Op::DIV;
    case LUA_OPIDIV:
        return Op::IDIV;
    case LUA_OPBAND:
        return Op::BAND;
    case LUA_OPBOR:
        return Op::BOR;
    case LUA_OPBXOR:
        return Op::BXOR;
    case LUA_OPSHL:
        return Op::SHL;
    case LUA_OPSHR:
        return Op::SHR;
    case LUA_OPUNM:
        return Op::NEG;
    default:
        return Op::BNOT;
    }
}

} // namespace

// NOLINTBEGIN(readability-identifier-naming)

// ================================================================ state

lua_State* lua_newstate(lua_Alloc f, void* ud)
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

void lua_close(lua_State* l)
{
    delete l;
}

lua_Alloc lua_getallocf(lua_State* l, void** ud)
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
    lua_Debug ar;
    ar.event = LUA_HOOKCOUNT;
    reinterpret_cast<lua_Hook>(s->hookTarget())(s, &ar);
}
} // namespace

void lua_sethook(lua_State* l, lua_Hook f, int eventMask, int instructions)
{
    if(f == nullptr || (eventMask & LUA_MASKCOUNT) == 0 || instructions <= 0)
    {
        l->setHook(nullptr, 0);
        return;
    }
    l->setHookTarget(reinterpret_cast<State::GenericFn>(f));
    l->setHook(&hookTrampoline, instructions);
}

// ================================================================ stack

int lua_absindex(lua_State* l, int idx)
{
    if(idx > 0 || idx <= LUA_REGISTRYINDEX)
    {
        return idx;
    }
    return static_cast<int>(l->stack.size() - l->ci().base) + idx + 1;
}

int lua_gettop(lua_State* l)
{
    return static_cast<int>(l->stack.size() - l->ci().base);
}

void lua_settop(lua_State* l, int idx)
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

void lua_pushvalue(lua_State* l, int idx)
{
    Value v = at(l, idx);
    push(l, std::move(v));
}

void lua_rotate(lua_State* l, int idx, int n)
{
    const size_t first = l->ci().base + static_cast<size_t>(lua_absindex(l, idx)) - 1;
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

void lua_copy(lua_State* l, int from, int to)
{
    Value v = at(l, from);
    at(l, to) = std::move(v);
}

int lua_checkstack(lua_State* l, int n)
{
    return l->stack.size() + static_cast<size_t>(n) <= jitkc::jkl::MAX_STACK ? 1 : 0;
}

void lua_insert(lua_State* l, int idx)
{
    lua_rotate(l, idx, 1);
}

void lua_remove(lua_State* l, int idx)
{
    lua_rotate(l, idx, -1);
    lua_pop(l, 1);
}

void lua_replace(lua_State* l, int idx)
{
    lua_copy(l, -1, idx);
    lua_pop(l, 1);
}

// ================================================================ access

int lua_type(lua_State* l, int idx)
{
    if(isNone(l, idx))
    {
        return LUA_TNONE;
    }
    return typeOf(at(l, idx));
}

const char* lua_typename(lua_State* /*l*/, int tp)
{
    return State::kindName(static_cast<Kind>(tp));
}

int lua_isnumber(lua_State* l, int idx)
{
    Value n;
    return jitkc::jkl::valueToNumber(at(l, idx), n) ? 1 : 0;
}

int lua_isstring(lua_State* l, int idx)
{
    const Value& v = at(l, idx);
    return (v.isStr() || v.isNumber()) ? 1 : 0;
}

int lua_isinteger(lua_State* l, int idx)
{
    return at(l, idx).isInt() ? 1 : 0;
}

int lua_iscfunction(lua_State* l, int idx)
{
    return at(l, idx).tag() == Tag::HOSTFN ? 1 : 0;
}

lua_Number lua_tonumberx(lua_State* l, int idx, int* isnum)
{
    Value n;
    const bool ok = jitkc::jkl::valueToNumber(at(l, idx), n);
    if(isnum != nullptr)
    {
        *isnum = ok ? 1 : 0;
    }
    return ok ? n.num() : 0;
}

lua_Integer lua_tointegerx(lua_State* l, int idx, int* isnum)
{
    int64_t i = 0;
    const bool ok = jitkc::jkl::valueToInt(at(l, idx), i);
    if(isnum != nullptr)
    {
        *isnum = ok ? 1 : 0;
    }
    return ok ? i : 0;
}

int lua_toboolean(lua_State* l, int idx)
{
    return at(l, idx).truthy() ? 1 : 0;
}

const char* lua_tolstring(lua_State* l, int idx, size_t* len)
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

lua_Unsigned lua_rawlen(lua_State* l, int idx)
{
    const Value& v = at(l, idx);
    switch(v.tag())
    {
    case Tag::STR:
        return v.str()->len;
    case Tag::TABLE:
        return static_cast<lua_Unsigned>(v.table()->border());
    case Tag::USERDATA:
        return v.userdata()->size;
    default:
        return 0;
    }
}

void* lua_touserdata(lua_State* l, int idx)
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

const void* lua_topointer(lua_State* l, int idx)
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

int lua_rawequal(lua_State* l, int a, int b)
{
    if(isNone(l, a) || isNone(l, b))
    {
        return 0;
    }
    return jitkc::jkl::rawEqual(at(l, a), at(l, b)) ? 1 : 0;
}

int lua_compare(lua_State* l, int a, int b, int op)
{
    if(isNone(l, a) || isNone(l, b))
    {
        return 0;
    }
    const Value x = at(l, a);
    const Value y = at(l, b);
    switch(op)
    {
    case LUA_OPEQ:
        return l->equal(x, y) ? 1 : 0;
    case LUA_OPLT:
        return l->lessThan(x, y) ? 1 : 0;
    default:
        return l->lessEqual(x, y) ? 1 : 0;
    }
}

void lua_arith(lua_State* l, int op)
{
    if(op == LUA_OPUNM || op == LUA_OPBNOT)
    {
        lua_pushvalue(l, -1);
    }
    const Value a = at(l, -2);
    const Value b = at(l, -1);
    Value r = (op == LUA_OPUNM || op == LUA_OPBNOT) ? l->unaryOp(arithOp(op), a)
                                                    : l->arith(arithOp(op), a, b);
    lua_pop(l, 2);
    push(l, std::move(r));
}

// ================================================================ push

void lua_pushnil(lua_State* l)
{
    push(l, Value());
}

void lua_pushnumber(lua_State* l, lua_Number n)
{
    push(l, Value::number(n));
}

void lua_pushinteger(lua_State* l, lua_Integer n)
{
    push(l, Value::integer(n));
}

const char* lua_pushlstring(lua_State* l, const char* s, size_t len)
{
    push(l, l->newString(std::string_view(s, len)));
    return l->stack.back().str()->data();
}

const char* lua_pushstring(lua_State* l, const char* s)
{
    if(s == nullptr)
    {
        lua_pushnil(l);
        return nullptr;
    }
    return lua_pushlstring(l, s, std::strlen(s));
}

const char* lua_pushvfstring(lua_State* l, const char* fmt, va_list argp)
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
            l->runError(std::string("invalid option '%") + *p + "' to 'lua_pushfstring'");
        }
    }
    return lua_pushlstring(l, out.data(), out.size());
}

const char* lua_pushfstring(lua_State* l, const char* fmt, ...)
{
    va_list argp;
    va_start(argp, fmt);
    const char* r = lua_pushvfstring(l, fmt, argp);
    va_end(argp);
    return r;
}

void lua_pushcclosure(lua_State* l, lua_CFunction fn, int /*n*/)
{
    push(l, Value::hostFn(fn));
}

void lua_pushboolean(lua_State* l, int b)
{
    push(l, Value::boolean(b != 0));
}

void lua_pushlightuserdata(lua_State* l, void* p)
{
    push(l, Value::light(p));
}

void lua_pushglobaltable(lua_State* l)
{
    push(l, l->globals);
}

// ================================================================ get / set

int lua_getglobal(lua_State* l, const char* name)
{
    Value v = l->index(l->globals, l->newString(name));
    push(l, std::move(v));
    return typeOf(l->stack.back());
}

int lua_gettable(lua_State* l, int idx)
{
    const Value t = at(l, idx);
    const Value k = at(l, -1);
    Value v = l->index(t, k);
    at(l, -1) = std::move(v);
    return typeOf(l->stack.back());
}

int lua_getfield(lua_State* l, int idx, const char* k)
{
    const Value t = at(l, idx);
    Value v = l->index(t, l->newString(k));
    push(l, std::move(v));
    return typeOf(l->stack.back());
}

int lua_geti(lua_State* l, int idx, lua_Integer n)
{
    const Value t = at(l, idx);
    Value v = l->index(t, Value::integer(n));
    push(l, std::move(v));
    return typeOf(l->stack.back());
}

int lua_rawget(lua_State* l, int idx)
{
    const Value t = at(l, idx);
    Value v = t.table()->get(at(l, -1));
    at(l, -1) = std::move(v);
    return typeOf(l->stack.back());
}

int lua_rawgeti(lua_State* l, int idx, lua_Integer n)
{
    const Value t = at(l, idx);
    push(l, t.table()->getInt(n));
    return typeOf(l->stack.back());
}

void lua_createtable(lua_State* l, int narr, int /*nrec*/)
{
    Value t = l->newTable();
    if(narr > 0)
    {
        t.table()->arr.resize(static_cast<size_t>(narr));
    }
    push(l, std::move(t));
}

void* lua_newuserdatauv(lua_State* l, size_t size, int /*nuvalue*/)
{
    push(l, l->newUserdata(size));
    return l->stack.back().userdata()->data();
}

int lua_getmetatable(lua_State* l, int objindex)
{
    Value mt = l->getMetatable(at(l, objindex));
    if(mt.isNil())
    {
        return 0;
    }
    push(l, std::move(mt));
    return 1;
}

void lua_setglobal(lua_State* l, const char* name)
{
    const Value v = at(l, -1);
    l->setIndex(l->globals, l->newString(name), v);
    lua_pop(l, 1);
}

void lua_settable(lua_State* l, int idx)
{
    const Value t = at(l, idx);
    const Value k = at(l, -2);
    const Value v = at(l, -1);
    l->setIndex(t, k, v);
    lua_pop(l, 2);
}

void lua_setfield(lua_State* l, int idx, const char* k)
{
    const Value t = at(l, idx);
    const Value v = at(l, -1);
    l->setIndex(t, l->newString(k), v);
    lua_pop(l, 1);
}

void lua_seti(lua_State* l, int idx, lua_Integer n)
{
    const Value t = at(l, idx);
    const Value v = at(l, -1);
    l->setIndex(t, Value::integer(n), v);
    lua_pop(l, 1);
}

void lua_rawset(lua_State* l, int idx)
{
    const Value t = at(l, idx);
    const Value k = at(l, -2);
    const Value v = at(l, -1);
    l->rawSet(t.table(), k, v);
    lua_pop(l, 2);
}

void lua_rawseti(lua_State* l, int idx, lua_Integer n)
{
    const Value t = at(l, idx);
    const Value v = at(l, -1);
    t.table()->set(Value::integer(n), v);
    lua_pop(l, 1);
}

int lua_setmetatable(lua_State* l, int objindex)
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
    lua_pop(l, 1);
    return 1;
}

const char* lua_setupvalue(lua_State* l, int funcindex, int n)
{
    const Value f = at(l, funcindex);
    if(f.tag() != Tag::CLOSURE || n < 1 || static_cast<size_t>(n) > f.closure()->up.size())
    {
        return nullptr;
    }
    f.closure()->up[static_cast<size_t>(n) - 1]->v = at(l, -1);
    lua_pop(l, 1);
    return f.closure()->proto->ups[static_cast<size_t>(n) - 1].name.c_str();
}

// ================================================================ calls, errors, misc

void lua_call(lua_State* l, int nargs, int nresults)
{
    l->call(l->stack.size() - static_cast<size_t>(nargs) - 1, nresults, nullptr, true);
}

int lua_pcall(lua_State* l, int nargs, int nresults, int msgh)
{
    size_t errfunc = State::NO_HANDLER;
    if(msgh != 0)
    {
        errfunc = l->ci().base + static_cast<size_t>(lua_absindex(l, msgh)) - 1;
    }
    return l->pcall(l->stack.size() - static_cast<size_t>(nargs) - 1, nresults, errfunc);
}

int lua_error(lua_State* l)
{
    Value e = at(l, -1);
    l->throwValue(std::move(e));
}

int lua_next(lua_State* l, int idx)
{
    const Value t = at(l, idx);
    const Value key = at(l, -1);
    lua_pop(l, 1);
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

void lua_concat(lua_State* l, int n)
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
    lua_pop(l, n);
    push(l, std::move(r));
}

void lua_len(lua_State* l, int idx)
{
    Value v = l->length(at(l, idx));
    push(l, std::move(v));
}

size_t lua_stringtonumber(lua_State* l, const char* s)
{
    Value v;
    if(!jitkc::jkl::textToNumber(s, v))
    {
        return 0;
    }
    push(l, std::move(v));
    return std::strlen(s) + 1;
}

int lua_getstack(lua_State* l, int level, lua_Debug* ar)
{
    size_t i = 0;
    if(!l->frameAt(level, i))
    {
        return 0;
    }
    ar->i_ci = i;
    return 1;
}

int lua_getinfo(lua_State* l, const char* what, lua_Debug* ar)
{
    State::FrameInfo fi;
    Value fn;
    if(*what == '>')
    {
        fn = at(l, -1);
        lua_pop(l, 1);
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

int luaL_newmetatable(lua_State* l, const char* tname)
{
    if(luaL_getmetatable(l, tname) != LUA_TNIL)
    {
        return 0;
    }
    lua_pop(l, 1);
    lua_createtable(l, 0, 2);
    lua_pushstring(l, tname);
    lua_setfield(l, -2, "__name");
    lua_pushvalue(l, -1);
    lua_setfield(l, LUA_REGISTRYINDEX, tname);
    return 1;
}

void luaL_setmetatable(lua_State* l, const char* tname)
{
    luaL_getmetatable(l, tname);
    lua_setmetatable(l, -2);
}

void* luaL_testudata(lua_State* l, int ud, const char* tname)
{
    void* p = lua_touserdata(l, ud);
    if(p == nullptr || at(l, ud).tag() != Tag::USERDATA)
    {
        return nullptr;
    }
    if(lua_getmetatable(l, ud) == 0)
    {
        return nullptr;
    }
    luaL_getmetatable(l, tname);
    if(lua_rawequal(l, -1, -2) == 0)
    {
        p = nullptr;
    }
    lua_pop(l, 2);
    return p;
}

void* luaL_checkudata(lua_State* l, int ud, const char* tname)
{
    void* p = luaL_testudata(l, ud, tname);
    if(p == nullptr)
    {
        luaL_typeerror(l, ud, tname);
    }
    return p;
}

int luaL_getmetafield(lua_State* l, int obj, const char* e)
{
    if(lua_getmetatable(l, obj) == 0)
    {
        return LUA_TNIL;
    }
    const Value mt = at(l, -1);
    lua_pop(l, 1);
    Value v = mt.table()->get(l->newString(e));
    if(v.isNil())
    {
        return LUA_TNIL;
    }
    push(l, std::move(v));
    return lua_type(l, -1);
}

int luaL_callmeta(lua_State* l, int obj, const char* e)
{
    obj = lua_absindex(l, obj);
    if(luaL_getmetafield(l, obj, e) == LUA_TNIL)
    {
        return 0;
    }
    lua_pushvalue(l, obj);
    lua_call(l, 1, 1);
    return 1;
}

const char* luaL_tolstring(lua_State* l, int idx, size_t* len)
{
    idx = lua_absindex(l, idx);
    if(luaL_callmeta(l, idx, "__tostring") != 0)
    {
        if(lua_isstring(l, -1) == 0)
        {
            luaL_error(l, "'__tostring' must return a string");
        }
    }
    else
    {
        switch(lua_type(l, idx))
        {
        case LUA_TNUMBER:
        case LUA_TSTRING:
        case LUA_TBOOLEAN:
        case LUA_TNIL:
        {
            const std::string s = l->toStringBasic(at(l, idx));
            lua_pushlstring(l, s.data(), s.size());
            break;
        }
        default:
        {
            const int tt = luaL_getmetafield(l, idx, "__name");
            const std::string kind
                = tt == LUA_TSTRING ? lua_tostring(l, -1) : luaL_typename(l, idx);
            std::array<char, 32> buf{};
            std::snprintf(buf.data(), buf.size(), "%p", lua_topointer(l, idx));
            const std::string s = kind + ": " + buf.data();
            if(tt != LUA_TNIL)
            {
                lua_pop(l, 1);
            }
            lua_pushlstring(l, s.data(), s.size());
            break;
        }
        }
    }
    return lua_tolstring(l, -1, len);
}

int luaL_argerror(lua_State* l, int arg, const char* extramsg)
{
    lua_Debug ar;
    if(lua_getstack(l, 0, &ar) == 0)
    {
        return luaL_error(l, "bad argument #%d (%s)", arg, extramsg);
    }
    lua_getinfo(l, "n", &ar);
    if(std::strcmp(ar.namewhat, "method") == 0)
    {
        --arg;
        if(arg == 0)
        {
            return luaL_error(l, "calling '%s' on bad self (%s)", ar.name, extramsg);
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
    return luaL_error(l, "bad argument #%d to '%s' (%s)", arg, name.c_str(), extramsg);
}

int luaL_typeerror(lua_State* l, int arg, const char* tname)
{
    std::string typearg;
    if(luaL_getmetafield(l, arg, "__name") == LUA_TSTRING)
    {
        typearg = lua_tostring(l, -1);
    }
    else if(lua_type(l, arg) == LUA_TLIGHTUSERDATA)
    {
        typearg = "light userdata";
    }
    else
    {
        typearg = luaL_typename(l, arg);
    }
    const std::string msg = std::string(tname) + " expected, got " + typearg;
    return luaL_argerror(l, arg, lua_pushstring(l, msg.c_str()));
}

namespace
{
void tagError(lua_State* l, int arg, int tag)
{
    luaL_typeerror(l, arg, lua_typename(l, tag));
}
} // namespace

const char* luaL_checklstring(lua_State* l, int arg, size_t* len)
{
    const char* s = lua_tolstring(l, arg, len);
    if(s == nullptr)
    {
        tagError(l, arg, LUA_TSTRING);
    }
    return s;
}

const char* luaL_optlstring(lua_State* l, int arg, const char* def, size_t* len)
{
    if(lua_isnoneornil(l, arg))
    {
        if(len != nullptr)
        {
            *len = def != nullptr ? std::strlen(def) : 0;
        }
        return def;
    }
    return luaL_checklstring(l, arg, len);
}

lua_Number luaL_checknumber(lua_State* l, int arg)
{
    int isnum = 0;
    const lua_Number d = lua_tonumberx(l, arg, &isnum);
    if(isnum == 0)
    {
        tagError(l, arg, LUA_TNUMBER);
    }
    return d;
}

lua_Number luaL_optnumber(lua_State* l, int arg, lua_Number def)
{
    return lua_isnoneornil(l, arg) ? def : luaL_checknumber(l, arg);
}

lua_Integer luaL_checkinteger(lua_State* l, int arg)
{
    int isnum = 0;
    const lua_Integer d = lua_tointegerx(l, arg, &isnum);
    if(isnum == 0)
    {
        if(lua_isnumber(l, arg) != 0)
        {
            luaL_argerror(l, arg, "number has no integer representation");
        }
        else
        {
            tagError(l, arg, LUA_TNUMBER);
        }
    }
    return d;
}

lua_Integer luaL_optinteger(lua_State* l, int arg, lua_Integer def)
{
    return lua_isnoneornil(l, arg) ? def : luaL_checkinteger(l, arg);
}

void luaL_checkstack(lua_State* l, int sz, const char* msg)
{
    if(lua_checkstack(l, sz) == 0)
    {
        if(msg != nullptr)
        {
            luaL_error(l, "stack overflow (%s)", msg);
        }
        luaL_error(l, "stack overflow");
    }
}

void luaL_checktype(lua_State* l, int arg, int t)
{
    if(lua_type(l, arg) != t)
    {
        tagError(l, arg, t);
    }
}

void luaL_checkany(lua_State* l, int arg)
{
    if(lua_type(l, arg) == LUA_TNONE)
    {
        luaL_argerror(l, arg, "value expected");
    }
}

void luaL_where(lua_State* l, int lvl)
{
    const std::string w = l->where(lvl);
    lua_pushlstring(l, w.data(), w.size());
}

int luaL_error(lua_State* l, const char* fmt, ...)
{
    va_list argp;
    va_start(argp, fmt);
    luaL_where(l, 1);
    lua_pushvfstring(l, fmt, argp);
    va_end(argp);
    lua_concat(l, 2);
    return lua_error(l);
}

lua_Integer luaL_len(lua_State* l, int idx)
{
    lua_len(l, idx);
    int isnum = 0;
    const lua_Integer n = lua_tointegerx(l, -1, &isnum);
    if(isnum == 0)
    {
        luaL_error(l, "object length is not an integer");
    }
    lua_pop(l, 1);
    return n;
}

void luaL_setfuncs(lua_State* l, const luaL_Reg* regs, int /*nup*/)
{
    for(; regs->name != nullptr; ++regs)
    {
        if(regs->func == nullptr)
        {
            lua_pushboolean(l, 0);
        }
        else
        {
            lua_pushcfunction(l, regs->func);
        }
        lua_setfield(l, -2, regs->name);
    }
}

void luaL_requiref(lua_State* l, const char* modname, lua_CFunction openf, int glb)
{
    push(l, l->loaded);
    lua_getfield(l, -1, modname);
    if(lua_toboolean(l, -1) == 0)
    {
        lua_pop(l, 1);
        lua_pushcfunction(l, openf);
        lua_pushstring(l, modname);
        lua_call(l, 1, 1);
        lua_pushvalue(l, -1);
        lua_setfield(l, -3, modname);
    }
    lua_remove(l, -2);
    if(glb != 0)
    {
        lua_pushvalue(l, -1);
        lua_setglobal(l, modname);
    }
}

int luaL_loadbuffer(lua_State* l, const char* buff, size_t sz, const char* name)
{
    return l->load(std::string_view(buff, sz), name != nullptr ? name : "?");
}

void luaL_traceback(lua_State* l, lua_State* l1, const char* msg, int level)
{
    std::string m;
    if(msg != nullptr)
    {
        m = msg;
    }
    const std::string t = l1->traceback(msg != nullptr ? &m : nullptr, level);
    lua_pushlstring(l, t.data(), t.size());
}

// NOLINTEND(readability-identifier-naming)
