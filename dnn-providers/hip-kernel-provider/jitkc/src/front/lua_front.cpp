// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Lua front end: runs a kernel file's code section in a sandboxed Lua state that sees the
// descriptor's params as globals, the knob values as `knob`, target facts as `target`, and the
// `jitkc` builder module. Lua control flow runs at compile time; device control flow is jitkc.if_ /
// jitkc.for_. The front end is internal to jitkc: kernels never see the Lua C API.
#include "core/compiler.h"

#if JITKC_HAVE_LUA

// Lua is compiled as C++ (CMake: JITKC_LUA_AS_CXX), so lua_error unwinds with a C++ exception:
// destructors of the C++ locals in the jitkc.* functions below run when a kernel error is raised,
// and a C++ exception from the builder cannot cross C frames without unwind tables.
#if JITKC_LUA_AS_CXX
#include <lauxlib.h>
#include <lua.h>
#include <lualib.h>
#else
extern "C" {
#include <lauxlib.h>
#include <lua.h>
#include <lualib.h>
}
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace jitkc
{

bool haveLua()
{
    return true;
}

namespace
{

using namespace jitkc::ir;

const char* kValueMT = "jitkc.Value";
const char* kVarMT = "jitkc.Var";

struct LuaGen
{
    GenContext* gc;
    std::string error; // first error raised through the builder
    std::string kernelChunk; // the kernel file's chunk name ("vadd.jitkc"), for location chains
    std::vector<std::string> importing; // modules being loaded, outermost first (cycle detection)
};

LuaGen* gen(lua_State* L)
{
    lua_getfield(L, LUA_REGISTRYINDEX, "jitkc.gen");
    auto* g = static_cast<LuaGen*>(lua_touserdata(L, -1));
    lua_pop(L, 1);
    return g;
}
Builder& B(lua_State* L)
{
    return gen(L)->gc->b;
}

// Raises a Lua error if the builder has failed, so the error points at the kernel line.
void checkBuilder(lua_State* L)
{
    if(!B(L).ok())
        luaL_error(L, "%s", B(L).error().c_str());
}

void pushValue(lua_State* L, Value* v)
{
    auto** ud = static_cast<Value**>(lua_newuserdatauv(L, sizeof(Value*), 0));
    *ud = v;
    luaL_setmetatable(L, kValueMT);
}

Value* toValueOrNull(lua_State* L, int idx)
{
    if(auto** ud = static_cast<Value**>(luaL_testudata(L, idx, kValueMT)))
        return *ud;
    return nullptr;
}

// The device value at idx, or a Lua error naming what was passed instead. Methods and
// metamethods can be reached with any receiver (`local f = v.type; f(5)`), so none may assume one.
Value* checkValue(lua_State* L, int idx, const char* what)
{
    if(Value* v = toValueOrNull(L, idx))
        return v;
    luaL_error(L, "%s: expected a device value, got %s", what, luaL_typename(L, idx));
    return nullptr;
}

// Integer argument in [lo, hi] (optional when def is given); no silent truncation to int/uint32.
int64_t intArg(lua_State* L,
               int idx,
               int64_t lo,
               int64_t hi,
               const char* what,
               std::optional<int64_t> def = std::nullopt)
{
    int64_t v = def && lua_isnoneornil(L, idx) ? *def : luaL_checkinteger(L, idx);
    if(v < lo || v > hi)
        luaL_error(L,
                   "%s: %I is out of range [%I, %I]",
                   what,
                   static_cast<lua_Integer>(v),
                   static_cast<lua_Integer>(lo),
                   static_cast<lua_Integer>(hi));
    return v;
}

Type parseTypeArg(lua_State* L, int idx)
{
    const char* s = luaL_checkstring(L, idx);
    auto t = parseType(s);
    if(!t)
        luaL_error(
            L, "unknown type '%s' (use f16, bf16, f32, i32, vec<f16,8>, ptr<f32,global>, ...)", s);
    return *t;
}

// Converts a Lua value to an IR value of type `like` (numbers become constants of that type).
Value* toValue(lua_State* L, int idx, const Type* like)
{
    if(Value* v = toValueOrNull(L, idx))
        return v;
    if(lua_isboolean(L, idx))
        return B(L).constInt(Type::scalarTy(Scalar::I1), lua_toboolean(L, idx));
    if(lua_isnumber(L, idx))
    {
        Type t = like ? *like
                      : (lua_isinteger(L, idx) ? Type::scalarTy(Scalar::I32)
                                               : Type::scalarTy(Scalar::F32));
        if(t.isPointer())
            t = Type::scalarTy(Scalar::I32);
        if(t.isFloatElem())
            return B(L).constFloat(t, lua_tonumber(L, idx));
        if(!lua_isinteger(L, idx))
            luaL_error(L,
                       "number %f used where an integer of type %s is needed",
                       lua_tonumber(L, idx),
                       t.str().c_str());
        return B(L).constInt(t, lua_tointeger(L, idx));
    }
    luaL_error(L, "expected a device value or number, got %s", luaL_typename(L, idx));
    return nullptr;
}

// The source line being executed ("vector_add.jitkc:12"), or "" when no Lua frame is active.
// Stamped on every IR op and value, and used to prefix print(). When the innermost line is in an
// imported module, the kernel line that (indirectly) called it comes first:
// "vadd.jitkc:93 via std/wmma.lua:40".
std::string kernelLocation(lua_State* L)
{
    lua_Debug ar;
    std::string inner;
    for(int level = 0; lua_getstack(L, level, &ar); ++level)
    {
        if(!lua_getinfo(L, "Sl", &ar))
            break;
        if(ar.currentline <= 0 || !ar.source || ar.source[0] != '@')
            continue;
        std::string here = std::string(ar.short_src) + ":" + std::to_string(ar.currentline);
        bool isKernel = ar.short_src == gen(L)->kernelChunk;
        if(inner.empty())
        {
            if(isKernel)
                return here;
            inner = here;
        }
        else if(isKernel)
            return here + " via " + inner;
    }
    return inner;
}

// Binary op with number promotion against the other operand's type.
int binop(lua_State* L, OpKind k, bool isUnsigned = false)
{
    Value* a = toValueOrNull(L, 1);
    Value* b = toValueOrNull(L, 2);
    const Type* like = a ? &a->type : b ? &b->type : nullptr;
    Value* x = toValue(L, 1, like);
    Value* y = toValue(L, 2, like);
    Value* r = B(L).binary(k, x, y, isUnsigned);
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}

int l_add(lua_State* L)
{
    return binop(L, OpKind::Add);
}
int l_sub(lua_State* L)
{
    return binop(L, OpKind::Sub);
}
int l_mul(lua_State* L)
{
    return binop(L, OpKind::Mul);
}
int l_div(lua_State* L)
{
    return binop(L, OpKind::Div);
}
int l_mod(lua_State* L)
{
    return binop(L, OpKind::Rem);
}
// a // b on integer device values is IR div: it truncates toward zero like C (-7 // 2 == -3 on
// the device), unlike Lua's floor division of numbers. On floats it is an error, since Lua's
// `//` promises a floor that `/` does not give.
int l_idiv(lua_State* L)
{
    Value* a = toValueOrNull(L, 1);
    Value* b = toValueOrNull(L, 2);
    if(!a && !b)
        return luaL_error(L,
                          "'//': expected a device value, got %s and %s",
                          luaL_typename(L, 1),
                          luaL_typename(L, 2));
    const Type& t = a ? a->type : b->type;
    if(t.isFloatElem())
        return luaL_error(
            L,
            "'//' on a %s device value: use '/' (and jitkc.floor if you need a floor)",
            t.str().c_str());
    return binop(L, OpKind::Div);
}
// Unsigned integer forms: jitkc.udiv(a, b), jitkc.urem(a, b), jitkc.ushr(a, b) (logical shift).
int b_udiv(lua_State* L)
{
    return binop(L, OpKind::Div, true);
}
int b_urem(lua_State* L)
{
    return binop(L, OpKind::Rem, true);
}
int b_ushr(lua_State* L)
{
    return binop(L, OpKind::Shr, true);
}
int l_band(lua_State* L)
{
    return binop(L, OpKind::And);
}
int l_bor(lua_State* L)
{
    return binop(L, OpKind::Or);
}
int l_bxor(lua_State* L)
{
    return binop(L, OpKind::Xor);
}
int l_shl(lua_State* L)
{
    return binop(L, OpKind::Shl);
}
int l_shr(lua_State* L)
{
    return binop(L, OpKind::Shr);
}
int l_unm(lua_State* L)
{
    Value* r = B(L).unary(OpKind::Neg, toValue(L, 1, nullptr));
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}

int cmpop(lua_State* L, CmpPred p, bool isUnsigned = false)
{
    Value* a = toValueOrNull(L, 1);
    Value* b = toValueOrNull(L, 2);
    const Type* like = a ? &a->type : b ? &b->type : nullptr;
    Value* r = B(L).cmp(p, toValue(L, 1, like), toValue(L, 2, like), isUnsigned);
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}
int l_lt(lua_State* L)
{
    return cmpop(L, CmpPred::Lt);
}
int l_le(lua_State* L)
{
    return cmpop(L, CmpPred::Le);
}
int l_gt(lua_State* L)
{
    return cmpop(L, CmpPred::Gt);
}
int l_ge(lua_State* L)
{
    return cmpop(L, CmpPred::Ge);
}
int l_eq(lua_State* L)
{
    return cmpop(L, CmpPred::Eq);
}
int l_ne(lua_State* L)
{
    return cmpop(L, CmpPred::Ne);
}
int l_ult(lua_State* L)
{
    return cmpop(L, CmpPred::Lt, true);
}
int l_ule(lua_State* L)
{
    return cmpop(L, CmpPred::Le, true);
}
int l_ugt(lua_State* L)
{
    return cmpop(L, CmpPred::Gt, true);
}
int l_uge(lua_State* L)
{
    return cmpop(L, CmpPred::Ge, true);
}

// Lua's relational operators must return a Lua boolean, so they cannot build a device compare.
// Without these, `a == b` silently compares object identity; `a < b` gave a cryptic error.
// Note Lua only consults __eq when both sides are device values: `v == 3` is always false and
// `v == v` always true without reaching here.
int l_eq_meta(lua_State* L)
{
    return luaL_error(L,
                      "'==' / '~=' on device values compares Lua object identity: use a:eq(b) / "
                      "a:ne(b) (or jitkc.eq / jitkc.ne) for device comparisons");
}
int l_lt_meta(lua_State* L)
{
    return luaL_error(
        L,
        "'<' / '>' on device values: use a:lt(b) / a:gt(b) (or jitkc.lt / jitkc.gt) for "
        "device comparisons");
}
int l_le_meta(lua_State* L)
{
    return luaL_error(
        L,
        "'<=' / '>=' on device values: use a:le(b) / a:ge(b) (or jitkc.le / jitkc.ge) "
        "for device comparisons");
}

// ptr[i] -> load; ptr[i] = v -> store. String keys are methods.
int l_value_index(lua_State* L)
{
    if(lua_type(L, 2) == LUA_TSTRING)
    {
        luaL_getmetatable(L, kValueMT);
        lua_getfield(L, -1, "methods");
        lua_getfield(L, -1, lua_tostring(L, 2));
        if(lua_isnil(L, -1))
            return luaL_error(L, "device value has no method '%s'", lua_tostring(L, 2));
        return 1;
    }
    Value* p = checkValue(L, 1, "indexing");
    if(!p->type.isPointer())
        return luaL_error(L, "indexing a non-pointer value of type %s", p->type.str().c_str());
    Value* at = B(L).ptrAdd(p, toValue(L, 2, nullptr));
    Type et = p->type.elementType();
    Value* r = B(L).load(at, et);
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}

int l_value_newindex(lua_State* L)
{
    Value* p = checkValue(L, 1, "store");
    if(!p->type.isPointer())
        return luaL_error(
            L, "storing through a non-pointer value of type %s", p->type.str().c_str());
    Type et = p->type.elementType();
    Value* at = B(L).ptrAdd(p, toValue(L, 2, nullptr));
    Value* v = toValue(L, 3, &et);
    if(v->type != et && v->type.isScalar())
        v = B(L).cast(v, et);
    B(L).store(at, v);
    checkBuilder(L);
    return 0;
}

int l_value_tostring(lua_State* L)
{
    Value* v = checkValue(L, 1, "tostring");
    lua_pushfstring(L, "<%%%d : %s>", static_cast<int>(v->id), v->type.str().c_str());
    return 1;
}

// ---- methods

int m_type(lua_State* L)
{
    lua_pushstring(L, checkValue(L, 1, "type")->type.str().c_str());
    return 1;
}
int m_cast(lua_State* L)
{
    Value* r = B(L).cast(toValue(L, 1, nullptr), parseTypeArg(L, 2));
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}
int m_ucast(lua_State* L)
{
    Value* r = B(L).ucast(toValue(L, 1, nullptr), parseTypeArg(L, 2));
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}
int m_bitcast(lua_State* L)
{
    Value* r = B(L).bitcast(toValue(L, 1, nullptr), parseTypeArg(L, 2));
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}
int m_at(lua_State* L)
{
    Value* r = B(L).ptrAdd(toValue(L, 1, nullptr), toValue(L, 2, nullptr));
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}
// p:gep(T, i1, i2, ...): LLVM's multi-index getelementptr over the aggregate type T ("[64 x [72 x f16]]",
// "vec<f32,4>", "f16"); numbers become i32 indices. Wrap in jitkc.ir_flags("inbounds"[,"nuw"]) for the
// GEP's no-wrap flags. Returns a pointer to T's innermost scalar.
int m_gep(lua_State* L)
{
    Value* p = checkValue(L, 1, "gep");
    const char* t = luaL_checkstring(L, 2);
    const int n = lua_gettop(L);
    if(n < 3)
        return luaL_error(L, "gep: needs at least one index");
    const Type i32 = Type::scalarTy(Scalar::I32);
    std::vector<Value*> idx;
    for(int i = 3; i <= n; ++i)
        idx.push_back(toValue(L, i, &i32));
    Value* r = B(L).gep(p, t, idx);
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}
// ---- memory model: ordered atomics, fences, atomic loads/stores, spin loops, waits

Ordering parseOrder(lua_State* L, const std::string& o, const char* what)
{
    if(o == "relaxed" || o == "monotonic")
        return Ordering::Monotonic;
    if(o == "acquire")
        return Ordering::Acquire;
    if(o == "release")
        return Ordering::Release;
    if(o == "acq_rel")
        return Ordering::AcqRel;
    if(o == "seq_cst")
        return Ordering::SeqCst;
    luaL_error(
        L, "%s: unknown order '%s' (relaxed, acquire, release, acq_rel, seq_cst)", what, o.c_str());
    return Ordering::Monotonic;
}

SyncScope parseScope(lua_State* L, const std::string& sc, const char* what)
{
    if(sc == "system")
        return SyncScope::System;
    if(sc == "agent")
        return SyncScope::Agent;
    if(sc == "workgroup")
        return SyncScope::Workgroup;
    if(sc == "wave" || sc == "wavefront")
        return SyncScope::Wavefront;
    if(sc == "cluster")
        return SyncScope::Cluster;
    luaL_error(L,
               "%s: unknown scope '%s' (wave, workgroup, agent, system; cluster on gfx1250)",
               what,
               sc.c_str());
    return SyncScope::Agent;
}

uint16_t parseMd(lua_State* L, int idx, const char* what)
{
    std::vector<std::string> names;
    if(lua_type(L, idx) == LUA_TSTRING)
    {
        std::string spec = lua_tostring(L, idx);
        size_t pos = 0;
        while(pos <= spec.size())
        {
            size_t c = spec.find(',', pos);
            std::string t = spec.substr(pos, c == std::string::npos ? std::string::npos : c - pos);
            if(!t.empty())
                names.push_back(t);
            if(c == std::string::npos)
                break;
            pos = c + 1;
        }
    }
    else if(lua_istable(L, idx))
    {
        idx = lua_absindex(L, idx);
        for(lua_Integer i = 1; i <= luaL_len(L, idx); ++i)
        {
            lua_geti(L, idx, i);
            if(lua_type(L, -1) != LUA_TSTRING)
                luaL_error(L, "%s: md entries are strings", what);
            names.push_back(lua_tostring(L, -1));
            lua_pop(L, 1);
        }
    }
    else if(!lua_isnoneornil(L, idx))
        luaL_error(L, "%s: md must be a string or a list of strings", what);
    uint16_t md = 0;
    for(const std::string& n : names)
    {
        if(n == "no_fine_grained")
            md |= MdNoFineGrained;
        else if(n == "no_remote")
            md |= MdNoRemote;
        else if(n == "ignore_denormal")
            md |= MdIgnoreDenormal;
        else if(n == "invariant_load")
            md |= MdInvariantLoad;
        else if(n == "last_use")
            md |= MdLastUse;
        else if(n == "nontemporal")
            md |= MdNontemporal;
        else
            luaL_error(L,
                       "%s: unknown md '%s' (no_fine_grained, no_remote, ignore_denormal, "
                       "invariant_load, last_use, nontemporal)",
                       what,
                       n.c_str());
    }
    return md;
}

// Reads an options table {order =, scope =, md =, fail_order =, weak =, align =}. A key outside
// `allowed` is an error (a misspelled key must not silently mean the default).
MemAttrs memOpts(lua_State* L,
                 int idx,
                 const char* what,
                 Ordering defOrder,
                 SyncScope defScope,
                 const char* allowed,
                 uint32_t* align = nullptr)
{
    MemAttrs m;
    m.ordering = defOrder;
    m.scope = defScope;
    if(lua_isnoneornil(L, idx))
        return m;
    luaL_checktype(L, idx, LUA_TTABLE);
    idx = lua_absindex(L, idx);
    lua_pushnil(L);
    while(lua_next(L, idx))
    {
        if(lua_type(L, -2) != LUA_TSTRING
           || !std::strstr(allowed, (std::string(" ") + lua_tostring(L, -2) + " ").c_str()))
            luaL_error(L,
                       "%s: unknown option '%s' (allowed:%s)",
                       what,
                       lua_type(L, -2) == LUA_TSTRING ? lua_tostring(L, -2) : "?",
                       allowed);
        lua_pop(L, 1);
    }
    auto str = [&](const char* key, std::string& out) {
        lua_getfield(L, idx, key);
        bool has = !lua_isnil(L, -1);
        if(has)
            out = luaL_checkstring(L, -1);
        lua_pop(L, 1);
        return has;
    };
    std::string v;
    if(str("order", v))
        m.ordering = parseOrder(L, v, what);
    if(str("scope", v))
        m.scope = parseScope(L, v, what);
    if(str("fail_order", v))
        m.failOrdering = parseOrder(L, v, what);
    lua_getfield(L, idx, "md");
    m.md = parseMd(L, -1, what);
    lua_pop(L, 1);
    lua_getfield(L, idx, "weak");
    m.weak = lua_toboolean(L, -1);
    lua_pop(L, 1);
    if(align)
    {
        lua_getfield(L, idx, "align");
        if(!lua_isnil(L, -1))
            *align = static_cast<uint32_t>(intArg(L, -1, 0, kMaxAlign, "alignment", 0));
        lua_pop(L, 1);
    }
    return m;
}

// jitkc.atomic(op, p, v [, {order = "relaxed", scope = "agent", md = {...}}]) -> the old value.
// op: add, sub, and, or, xor, xchg, max, min, umax, umin; on float values add / sub / max / min are the
// float operations (also spelled fadd, fsub, fmax, fmin). Packed f16 / bf16 pairs: add, max, min.
int b_atomic(lua_State* L)
{
    std::string o = luaL_checkstring(L, 1);
    Value* p = toValue(L, 2, nullptr);
    Type et = p->type.isPointer() ? p->type.elementType() : Type::scalarTy(Scalar::I32);
    Value* v = toValue(L, 3, &et);
    const bool fl = v->type.isFloatElem();
    static const std::pair<const char*, RmwOp> names[] = {{"add", RmwOp::Add},
                                                          {"sub", RmwOp::Sub},
                                                          {"and", RmwOp::And},
                                                          {"or", RmwOp::Or},
                                                          {"xor", RmwOp::Xor},
                                                          {"xchg", RmwOp::Xchg},
                                                          {"max", RmwOp::Max},
                                                          {"min", RmwOp::Min},
                                                          {"umax", RmwOp::UMax},
                                                          {"umin", RmwOp::UMin},
                                                          {"fadd", RmwOp::FAdd},
                                                          {"fsub", RmwOp::FSub},
                                                          {"fmax", RmwOp::FMax},
                                                          {"fmin", RmwOp::FMin}};
    int found = -1;
    for(int i = 0; i < 14; ++i)
        if(o == names[i].first)
            found = i;
    if(found < 0)
        return luaL_error(L,
                          "jitkc.atomic: unknown op '%s' (add, sub, and, or, xor, xchg, max, min, "
                          "umax, umin; fadd, fsub, fmax, fmin)",
                          o.c_str());
    RmwOp op = names[found].second;
    if(fl && (op == RmwOp::Add || op == RmwOp::Sub || op == RmwOp::Max || op == RmwOp::Min))
        op = op == RmwOp::Add   ? RmwOp::FAdd
             : op == RmwOp::Sub ? RmwOp::FSub
             : op == RmwOp::Max ? RmwOp::FMax
                                : RmwOp::FMin;
    MemAttrs m
        = memOpts(L, 4, "jitkc.atomic", Ordering::Monotonic, SyncScope::Agent, " order scope md ");
    Value* r = B(L).atomicRmw(op, p, v, m);
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}

// jitkc.atomic_cas(p, expected, desired [, {order = "relaxed", fail_order, scope = "agent", weak, md}])
//   -> old value, success (i1). fail_order defaults to the strongest a failure may have under order.
int b_atomic_cas(lua_State* L)
{
    Value* p = toValue(L, 1, nullptr);
    Type et = p->type.isPointer() ? p->type.elementType() : Type::scalarTy(Scalar::I32);
    Value* e = toValue(L, 2, &et);
    Value* d = toValue(L, 3, &et);
    MemAttrs m = memOpts(L,
                         4,
                         "jitkc.atomic_cas",
                         Ordering::Monotonic,
                         SyncScope::Agent,
                         " order fail_order scope weak md ");
    if(m.failOrdering == Ordering::NotAtomic)
        m.failOrdering = m.ordering == Ordering::AcqRel || m.ordering == Ordering::Acquire
                             ? Ordering::Acquire
                         : m.ordering == Ordering::SeqCst ? Ordering::SeqCst
                                                          : Ordering::Monotonic;
    std::vector<Value*> r = B(L).atomicCas(p, e, d, m);
    checkBuilder(L);
    pushValue(L, r[0]);
    pushValue(L, r[1]);
    return 2;
}

// jitkc.fence([order = "acq_rel" [, scope = "agent"]])
int b_fence(lua_State* L)
{
    Ordering o = parseOrder(L, luaL_optstring(L, 1, "acq_rel"), "jitkc.fence");
    SyncScope sc = parseScope(L, luaL_optstring(L, 2, "agent"), "jitkc.fence");
    B(L).fence(o, sc);
    checkBuilder(L);
    return 0;
}

// jitkc.repeat_until(function() ... return done end): a do-while loop. The body runs, then the loop is
// left when `done` (i1) is true, else the body runs again (`br i1 done, exit, body`). Spin waits on a
// flag another workgroup writes: an acquire load inside, e.g. flag:load(0, "i32", {order = "acquire"}).
int b_repeat_until(lua_State* L)
{
    luaL_checktype(L, 1, LUA_TFUNCTION);
    B(L).beginRepeat();
    checkBuilder(L);
    const int top = lua_gettop(L);
    lua_pushvalue(L, 1);
    lua_call(L, 0, LUA_MULTRET);
    if(lua_gettop(L) != top + 1)
        return luaL_error(L,
                          "jitkc.repeat_until: the body must return exactly one value, the exit "
                          "condition (got %d)",
                          lua_gettop(L) - top);
    Value* done = lua_isboolean(L, -1)
                      ? B(L).constInt(Type::scalarTy(Scalar::I1), lua_toboolean(L, -1))
                      : toValueOrNull(L, -1);
    if(!done)
        return luaL_error(
            L, "jitkc.repeat_until: the body returned a %s, not a device i1", luaL_typename(L, -1));
    lua_settop(L, top);
    B(L).endRepeat(done);
    checkBuilder(L);
    return 0;
}

// Counter waits in the target generation's form. s_waitcnt layouts: gfx9 vm[3:0,15:14] exp[6:4]
// lgkm[11:8]; gfx10 the same with lgkm[13:8]; gfx11 exp[2:0] lgkm[9:4] vm[15:10]; gfx12 and gfx1250 have
// split counters (s_wait_loadcnt / storecnt / dscnt / kmcnt / expcnt). n < 0 = do not wait on it.
// vs (vector stores): s_waitcnt_vscnt on gfx10/11, folded into vm on gfx9, storecnt on gfx12.
void emitWait(lua_State* L, int64_t vm, int64_t lgkm, int64_t exp, int64_t vs)
{
    Builder& b = B(L);
    const std::string& target = gen(L)->gc->target;
    const desc::TargetInfo* t = desc::findTarget(target);
    if(!t)
        luaL_error(L, "jitkc.wait: %s", desc::unknownTargetError(target).c_str());
    const int g = static_cast<int>(t->gfxMajor);
    auto need = [&](const char* what, int64_t n, int64_t max) {
        if(n > max)
            luaL_error(L,
                       "jitkc.wait: %s = %d is more than the %s counter holds on %s (%d)",
                       what,
                       static_cast<int>(n),
                       what,
                       target.c_str(),
                       static_cast<int>(max));
    };
    const Type i16 = Type::scalarTy(Scalar::I16), i32 = Type::scalarTy(Scalar::I32);
    if(g >= 12)
    {
        need("vm", vm, 63);
        need("lgkm", lgkm, 63);
        need("exp", exp, 7);
        need("vs", vs, 63);
        auto w = [&](const char* name, int64_t n) {
            if(n >= 0)
                b.intrinsic(std::string("llvm.amdgcn.s.wait.") + name,
                            Type::voidTy(),
                            {b.constInt(i16, n)});
        };
        w("loadcnt", vm);
        w("storecnt", vs);
        w("dscnt", lgkm);
        w("kmcnt", lgkm);
        w("expcnt", exp);
        return;
    }
    if(g == 9 && vs >= 0)
        vm = vm < 0 ? vs : std::min(vm, vs); // gfx9: stores count in vmcnt
    need("vm", vm, 63);
    need("exp", exp, 7);
    need("lgkm", lgkm, g == 9 ? 15 : 63);
    if(vm >= 0 || lgkm >= 0 || exp >= 0)
    {
        const int64_t v = vm < 0 ? 63 : vm, e = exp < 0 ? 7 : exp,
                      l = lgkm < 0 ? (g == 9 ? 15 : 63) : lgkm;
        const int64_t imm = g == 11 ? (e | (l << 4) | (v << 10))
                                    : ((v & 15) | ((v >> 4) << 14) | (e << 4) | (l << 8));
        b.intrinsic("llvm.amdgcn.s.waitcnt", Type::voidTy(), {b.constInt(i32, imm)});
    }
    if(g >= 10 && vs >= 0)
    {
        need("vs", vs, 63);
        b.inlineAsm("s_waitcnt_vscnt null, " + std::to_string(vs), "", Type::voidTy(), {}, true);
    }
}

// jitkc.wait{vm = n, lgkm = n, exp = n, vs = n}: wait until at most n operations of each named counter
// are outstanding (an absent counter is not waited on), in the target generation's encoding.
// jitkc.param_facts(mode): "assume" lowers the descriptor's facts on integer params into the IR (bounds
// as a `range` attribute, "p % m == 0" as llvm.assume), so LLVM may use them; "off" (default) keeps
// them host-side checks only. The host must check them before a launch (jitkc_artifact_check_args).
int b_param_facts(lua_State* L)
{
    std::string m = luaL_checkstring(L, 1);
    if(m != "assume" && m != "off")
        return luaL_error(
            L, "jitkc.param_facts: mode must be \"assume\" or \"off\", got \"%s\"", m.c_str());
    B(L).kernel().assumeParamFacts = m == "assume";
    return 0;
}

int b_wait(lua_State* L)
{
    luaL_checktype(L, 1, LUA_TTABLE);
    int64_t c[4] = {-1, -1, -1, -1};
    static const char* keys[] = {"vm", "lgkm", "exp", "vs"};
    lua_pushnil(L);
    while(lua_next(L, 1))
    {
        int k = -1;
        if(lua_type(L, -2) == LUA_TSTRING)
            for(int i = 0; i < 4; ++i)
                if(!std::strcmp(lua_tostring(L, -2), keys[i]))
                    k = i;
        if(k < 0)
            return luaL_error(L, "jitkc.wait: keys are vm, lgkm, exp, vs");
        c[k] = intArg(L, -1, 0, 1 << 16, keys[k]);
        lua_pop(L, 1);
    }
    emitWait(L, c[0], c[1], c[2], c[3]);
    checkBuilder(L);
    return 0;
}

// ---- inline asm, shuffles, unordered compares, alias scopes

// jitkc.asm(text, constraints, T, args... [, {side_effects = true}]): inline assembly (LLVM inline asm,
// AT&T dialect). T is "void" or the result type; constraints as LLVM's ("=v,v", "~{memory}"). The
// assembler checks the text for the target; an instruction the target lacks is a diagnostic.
// jitkc.asm(text, constraints, {T1, T2, ...}, args...): one result per output constraint ("=a,=a,0,1,v,v"),
// returned as Lua multiple results in output order (an LLVM struct return).
int b_asm(lua_State* L)
{
    std::string text = luaL_checkstring(L, 1);
    std::string cons = luaL_checkstring(L, 2);
    std::vector<Type> rts;
    const bool multi = lua_istable(L, 3);
    if(multi)
    {
        const lua_Integer n = luaL_len(L, 3);
        if(n < 1 || n > static_cast<lua_Integer>(kMaxAsmResults))
            return luaL_error(L,
                              "jitkc.asm: the result type table holds 1..%d types, got %d",
                              static_cast<int>(kMaxAsmResults),
                              static_cast<int>(n));
        for(lua_Integer i = 1; i <= n; ++i)
        {
            lua_geti(L, 3, i);
            const char* ts = lua_tostring(L, -1);
            auto t = ts ? parseType(ts) : std::nullopt;
            if(!t || t->isVoid())
                return luaL_error(L,
                                  "jitkc.asm: result type #%d must be a value type (\"f32\", "
                                  "\"vec<f32,4>\", ...), got %s",
                                  static_cast<int>(i),
                                  ts ? ts : luaL_typename(L, -1));
            rts.push_back(*t);
            lua_pop(L, 1);
        }
    }
    Type rt = multi ? Type::voidTy() : parseTypeArg(L, 3);
    int top = lua_gettop(L);
    bool se = true;
    if(top >= 4 && lua_istable(L, top))
    {
        lua_pushnil(L);
        while(lua_next(L, top))
        {
            if(lua_type(L, -2) != LUA_TSTRING || std::strcmp(lua_tostring(L, -2), "side_effects"))
                return luaL_error(L, "jitkc.asm: the only option is side_effects");
            se = lua_toboolean(L, -1);
            lua_pop(L, 1);
        }
        --top;
    }
    std::vector<Value*> args;
    for(int i = 4; i <= top; ++i)
        args.push_back(toValue(L, i, nullptr));
    if(multi)
    {
        std::vector<Value*> rs = B(L).inlineAsm(text, cons, rts, args, se);
        checkBuilder(L);
        luaL_checkstack(L, static_cast<int>(rs.size()), "jitkc.asm: too many results");
        for(Value* r : rs)
            pushValue(L, r);
        return static_cast<int>(rs.size());
    }
    Value* r = B(L).inlineAsm(text, cons, rt, args, se);
    checkBuilder(L);
    if(rt.isVoid())
        return 0;
    pushValue(L, r);
    return 1;
}

// jitkc.shuffle(a, b, {lanes...}): LLVM shufflevector; lane k < n takes a[k], n <= k < 2n takes b[k-n],
// -1 is a poison lane. The result has one lane per mask entry.
int b_shuffle(lua_State* L)
{
    Value* a = toValue(L, 1, nullptr);
    Value* b = toValue(L, 2, &a->type);
    luaL_checktype(L, 3, LUA_TTABLE);
    std::vector<int> mask;
    for(lua_Integer i = 1; i <= luaL_len(L, 3); ++i)
    {
        lua_geti(L, 3, i);
        mask.push_back(static_cast<int>(intArg(L, -1, -1, 2 * kMaxLanes, "shuffle: mask lane")));
        lua_pop(L, 1);
    }
    Value* r = B(L).shuffle(a, b, mask);
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}

// jitkc.concat(a, b): the lanes of a then b (one shufflevector).
int b_concat(lua_State* L)
{
    Value* a = toValue(L, 1, nullptr);
    Value* b = toValue(L, 2, &a->type);
    std::vector<int> mask;
    for(int i = 0; a->type.isVector() && i < static_cast<int>(2 * a->type.lanes); ++i)
        mask.push_back(i);
    Value* r = B(L).shuffle(a, b, mask);
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}

// jitkc.fcmp(pred, a, b): any LLVM float predicate: oeq one olt ole ogt oge ord uno ueq une ult ule ugt uge.
int b_fcmp(lua_State* L)
{
    std::string p = luaL_checkstring(L, 1);
    static const std::pair<const char*, CmpPred> preds[] = {{"oeq", CmpPred::Eq},
                                                            {"une", CmpPred::Ne},
                                                            {"olt", CmpPred::Lt},
                                                            {"ole", CmpPred::Le},
                                                            {"ogt", CmpPred::Gt},
                                                            {"oge", CmpPred::Ge},
                                                            {"ord", CmpPred::Ord},
                                                            {"uno", CmpPred::Uno},
                                                            {"one", CmpPred::One},
                                                            {"ueq", CmpPred::Ueq},
                                                            {"ult", CmpPred::ULt},
                                                            {"ule", CmpPred::ULe},
                                                            {"ugt", CmpPred::UGt},
                                                            {"uge", CmpPred::UGe}};
    for(const auto& [n, cp] : preds)
        if(p == n)
        {
            Value* a = toValueOrNull(L, 2);
            Value* b = toValueOrNull(L, 3);
            const Type* like = a ? &a->type : b ? &b->type : nullptr;
            Value* r = B(L).cmp(cp, toValue(L, 2, like), toValue(L, 3, like));
            checkBuilder(L);
            pushValue(L, r);
            return 1;
        }
    return luaL_error(L,
                      "jitkc.fcmp: unknown predicate '%s' (oeq one olt ole ogt oge ord uno ueq une "
                      "ult ule ugt uge)",
                      p.c_str());
}

// v:trunc(T): integer truncation keeping the low bits (to i1: the lowest bit; v:cast("i1") is v != 0).
int m_trunc(lua_State* L)
{
    Value* r = B(L).trunc(toValue(L, 1, nullptr), parseTypeArg(L, 2));
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}

// Alias scopes (LLVM scoped-noalias metadata). jitkc.alias_domain([name]) -> domain;
// jitkc.alias_scope(domain [, name]) -> scope; jitkc.alias({scope = {s...}, noalias = {s...}}, fn) runs fn
// with !alias.scope / !noalias on every load, store, atomic and intrinsic call it builds. A handle is
// the Lua integer the kernel table indexes, wrapped in a table {jitkc_alias = kind, id = n}.
const char* kAliasMT = "jitkc.Alias";
struct AliasHandle
{
    bool domain;
    uint32_t id;
};
int pushAlias(lua_State* L, bool domain, uint32_t id)
{
    auto* h = static_cast<AliasHandle*>(lua_newuserdatauv(L, sizeof(AliasHandle), 0));
    *h = {domain, id};
    luaL_setmetatable(L, kAliasMT);
    return 1;
}
AliasHandle* checkAlias(lua_State* L, int idx, bool domain, const char* what)
{
    auto* h = static_cast<AliasHandle*>(luaL_testudata(L, idx, kAliasMT));
    if(!h || h->domain != domain)
        luaL_error(L,
                   "%s: expected an alias %s (from jitkc.alias_%s)",
                   what,
                   domain ? "domain" : "scope",
                   domain ? "domain" : "scope");
    return h;
}
int b_alias_domain(lua_State* L)
{
    Kernel& k = B(L).kernel();
    if(k.aliasDomains.size() >= 4096)
        return luaL_error(L, "jitkc.alias_domain: at most 4096 domains");
    k.aliasDomains.push_back(luaL_optstring(L, 1, ""));
    return pushAlias(L, true, static_cast<uint32_t>(k.aliasDomains.size() - 1));
}
int b_alias_scope(lua_State* L)
{
    AliasHandle* d = checkAlias(L, 1, true, "jitkc.alias_scope");
    Kernel& k = B(L).kernel();
    if(k.aliasScopes.size() >= 65536)
        return luaL_error(L, "jitkc.alias_scope: at most 65536 scopes");
    k.aliasScopes.push_back({luaL_optstring(L, 2, ""), d->id});
    return pushAlias(L, false, static_cast<uint32_t>(k.aliasScopes.size() - 1));
}
int b_alias(lua_State* L)
{
    luaL_checktype(L, 1, LUA_TTABLE);
    luaL_checktype(L, 2, LUA_TFUNCTION);
    auto list = [&](const char* key) {
        std::vector<uint32_t> ids;
        lua_getfield(L, 1, key);
        if(!lua_isnil(L, -1))
        {
            luaL_checktype(L, -1, LUA_TTABLE);
            int t = lua_absindex(L, -1);
            for(lua_Integer i = 1; i <= luaL_len(L, t); ++i)
            {
                lua_geti(L, t, i);
                ids.push_back(checkAlias(L, -1, false, "jitkc.alias")->id);
                lua_pop(L, 1);
            }
        }
        lua_pop(L, 1);
        return ids;
    };
    lua_pushnil(L);
    while(lua_next(L, 1))
    {
        if(lua_type(L, -2) != LUA_TSTRING
           || (std::strcmp(lua_tostring(L, -2), "scope")
               && std::strcmp(lua_tostring(L, -2), "noalias")))
            return luaL_error(L, "jitkc.alias: options are scope and noalias");
        lua_pop(L, 1);
    }
    std::vector<uint32_t> sc = list("scope"), na = list("noalias");
    Builder& b = B(L);
    std::vector<uint32_t> savedS = b.aliasScopes(), savedN = b.noaliasScopes();
    b.setAlias(sc, na);
    lua_settop(L, 2);
    lua_call(L, 0, LUA_MULTRET);
    b.setAlias(savedS, savedN);
    return lua_gettop(L) - 1;
}

// ---- buffer resources (address space 8): byte offsets, hardware zero / drop past the records

bool isBuffer(const Value* p)
{
    return p->type.isPointer() && p->type.space == Space::Buffer;
}

// The integer type a buffer access of `t` moves (same bits): i16, i32 or vec<i32,n>.
Type bufferIntType(lua_State* L, const Type& t)
{
    uint32_t bits = scalarBits(t.scalar) * t.lanes;
    if(bits == 16)
        return Type::scalarTy(Scalar::I16);
    if(bits == 32)
        return Type::scalarTy(Scalar::I32);
    if(bits % 32 != 0 || bits > 128)
        luaL_error(L, "buffer access of %s: 16, 32, 64, 96 or 128 bits only", t.str().c_str());
    return Type::vectorTy(Scalar::I32, bits / 32);
}
std::string bufferMangle(const Type& t)
{
    return t.isVector() ? ".v" + std::to_string(t.lanes) + scalarName(t.scalar)
                        : std::string(".") + scalarName(t.scalar);
}

// buf:load(byte_offset, type): llvm.amdgcn.raw.ptr.buffer.load; an offset past the records reads 0.
int bufferLoad(lua_State* L, Value* rsrc)
{
    Builder& b = B(L);
    Type i32 = Type::scalarTy(Scalar::I32);
    Value* off = toValue(L, 2, &i32);
    if(lua_isnoneornil(L, 3))
        return luaL_error(L,
                          "buffer load needs a result type: buf:load(byte_offset, \"vec<f16,8>\")");
    Type t = parseTypeArg(L, 3);
    Type it = bufferIntType(L, t);
    Value* z = b.constInt(i32, 0);
    Value* r
        = b.intrinsic("llvm.amdgcn.raw.ptr.buffer.load" + bufferMangle(it), it, {rsrc, off, z, z});
    if(it != t)
        r = b.bitcast(r, t);
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}
// buf:store(byte_offset, v): llvm.amdgcn.raw.ptr.buffer.store; an offset past the records is dropped.
int bufferStore(lua_State* L, Value* rsrc)
{
    Builder& b = B(L);
    Type i32 = Type::scalarTy(Scalar::I32);
    Value* off = toValue(L, 2, &i32);
    Value* v = toValue(L, 3, nullptr);
    Type it = bufferIntType(L, v->type);
    if(it != v->type)
        v = b.bitcast(v, it);
    Value* z = b.constInt(i32, 0);
    b.intrinsic("llvm.amdgcn.raw.ptr.buffer.store" + bufferMangle(it),
                Type::voidTy(),
                {v, rsrc, off, z, z});
    checkBuilder(L);
    return 0;
}

// p:load(i, [type]) -- vector loads by passing vec<...>; align optional 4th arg
int m_load(lua_State* L)
{
    Value* p = toValue(L, 1, nullptr);
    if(isBuffer(p))
        return bufferLoad(L, p);
    Value* at = B(L).ptrAdd(p, toValue(L, 2, nullptr));
    Type t = lua_isnoneornil(L, 3) ? p->type.elementType() : parseTypeArg(L, 3);
    // 4th argument: an alignment, or options {order =, scope =, md =, align =}; with order it is an
    // atomic load (relaxed / acquire / seq_cst; scope default "agent").
    if(lua_istable(L, 4))
    {
        uint32_t align = 0;
        lua_getfield(L, 4, "order");
        const bool atomic = !lua_isnil(L, -1);
        lua_pop(L, 1);
        MemAttrs m = memOpts(L,
                             4,
                             "load",
                             atomic ? Ordering::Monotonic : Ordering::NotAtomic,
                             atomic ? SyncScope::Agent : SyncScope::System,
                             " order scope md align range ",
                             &align);
        // range = {lo, hi}: the loaded integer lies in [lo, hi] (LLVM !range; a violation is undefined).
        bool hasRange = false;
        int64_t lo = 0, hi = 0;
        lua_getfield(L, 4, "range");
        if(!lua_isnil(L, -1))
        {
            if(!lua_istable(L, -1) || luaL_len(L, -1) != 2)
                return luaL_error(L, "load: range must be {lo, hi} (inclusive)");
            if(!t.isScalar() || !t.isIntElem() || t.scalar == Scalar::I1)
                return luaL_error(
                    L, "load: range applies to integer scalar loads, not %s", t.str().c_str());
            lua_geti(L, -1, 1);
            lo = luaL_checkinteger(L, -1);
            lua_geti(L, -2, 2);
            hi = luaL_checkinteger(L, -1);
            lua_pop(L, 2);
            const unsigned bits = scalarBits(t.scalar);
            const int64_t smin = bits == 64 ? INT64_MIN : -(int64_t(1) << (bits - 1));
            const int64_t smax = bits == 64 ? INT64_MAX - 1 : (int64_t(1) << (bits - 1)) - 2;
            if(lo > hi || lo < smin || hi > smax)
                return luaL_error(
                    L,
                    "load: range {%I, %I} is empty or does not fit %s (hi at most %I)",
                    static_cast<lua_Integer>(lo),
                    static_cast<lua_Integer>(hi),
                    t.str().c_str(),
                    static_cast<lua_Integer>(smax));
            hasRange = true;
        }
        lua_pop(L, 1);
        Value* r = B(L).load(at, t, align, m);
        checkBuilder(L);
        if(hasRange)
        {
            Op* op = B(L).kernel().ops.back().get();
            op->hasRange = true;
            op->rangeLo = lo;
            op->rangeHi = hi;
        }
        pushValue(L, r);
        return 1;
    }
    uint32_t align = static_cast<uint32_t>(intArg(L, 4, 0, kMaxAlign, "alignment", 0));
    Value* r = B(L).load(at, t, align);
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}
int m_store(lua_State* L)
{
    Value* p = toValue(L, 1, nullptr);
    if(isBuffer(p))
        return bufferStore(L, p);
    Value* at = B(L).ptrAdd(p, toValue(L, 2, nullptr));
    Type et = p->type.elementType();
    Value* v = toValue(L, 3, &et);
    // 4th argument: an alignment, or options {order =, scope =, align =}; with order it is an atomic
    // store (relaxed / release / seq_cst; scope default "agent").
    if(lua_istable(L, 4))
    {
        uint32_t align = 0;
        lua_getfield(L, 4, "order");
        const bool atomic = !lua_isnil(L, -1);
        lua_pop(L, 1);
        MemAttrs m = memOpts(L,
                             4,
                             "store",
                             atomic ? Ordering::Monotonic : Ordering::NotAtomic,
                             atomic ? SyncScope::Agent : SyncScope::System,
                             " order scope md align ",
                             &align);
        B(L).store(at, v, align, m);
        checkBuilder(L);
        return 0;
    }
    uint32_t align = static_cast<uint32_t>(intArg(L, 4, 0, kMaxAlign, "alignment", 0));
    B(L).store(at, v, align);
    checkBuilder(L);
    return 0;
}
int m_extract(lua_State* L)
{
    Value* r
        = B(L).vecExtract(toValue(L, 1, nullptr), intArg(L, 2, 0, kMaxLanes - 1, "extract index"));
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}
int m_insert(lua_State* L)
{
    Value* v = toValue(L, 1, nullptr);
    Type et = v->type.elementType();
    Value* r
        = B(L).vecInsert(v, toValue(L, 3, &et), intArg(L, 2, 0, kMaxLanes - 1, "insert index"));
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}

// ---- jitkc module

int b_const(lua_State* L)
{
    Type t = parseTypeArg(L, 1);
    Value* r = t.isFloatElem() ? B(L).constFloat(t, luaL_checknumber(L, 2))
                               : B(L).constInt(t, luaL_checkinteger(L, 2));
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}
int b_thread_id(lua_State* L)
{
    pushValue(L, B(L).threadId(static_cast<int>(intArg(L, 1, 0, 2, "thread_id: dim", 0))));
    checkBuilder(L);
    return 1;
}
int b_block_id(lua_State* L)
{
    pushValue(L, B(L).blockId(static_cast<int>(intArg(L, 1, 0, 2, "block_id: dim", 0))));
    checkBuilder(L);
    return 1;
}
int b_block_size(lua_State* L)
{
    int d = static_cast<int>(intArg(L, 1, 0, 2, "block_size: dim", 0));
    lua_pushinteger(L, B(L).kernel().workgroupSize[d]);
    return 1;
}
int b_global_id(lua_State* L)
{
    int d = static_cast<int>(intArg(L, 1, 0, 2, "global_id: dim", 0));
    Builder& b = B(L);
    Type i32 = Type::scalarTy(Scalar::I32);
    Value* r = b.binary(
        OpKind::Add,
        b.binary(OpKind::Mul, b.blockId(d), b.constInt(i32, b.kernel().workgroupSize[d])),
        b.threadId(d));
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}
int unaryFn(lua_State* L, OpKind k)
{
    Value* r = B(L).unary(k, toValue(L, 1, nullptr));
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}
int b_sqrt(lua_State* L)
{
    return unaryFn(L, OpKind::Sqrt);
}
int b_rsqrt(lua_State* L)
{
    return unaryFn(L, OpKind::Rsqrt);
}
int b_exp(lua_State* L)
{
    return unaryFn(L, OpKind::Exp);
}
int b_exp2(lua_State* L)
{
    return unaryFn(L, OpKind::Exp2);
}
int b_log(lua_State* L)
{
    return unaryFn(L, OpKind::Log);
}
int b_log2(lua_State* L)
{
    return unaryFn(L, OpKind::Log2);
}
int b_abs(lua_State* L)
{
    return unaryFn(L, OpKind::Abs);
}
int b_floor(lua_State* L)
{
    return unaryFn(L, OpKind::Floor);
}
int b_ceil(lua_State* L)
{
    return unaryFn(L, OpKind::Ceil);
}
int b_not(lua_State* L)
{
    return unaryFn(L, OpKind::Not);
}
int b_min(lua_State* L)
{
    return binop(L, OpKind::Min);
}
int b_max(lua_State* L)
{
    return binop(L, OpKind::Max);
}
int b_and(lua_State* L)
{
    return binop(L, OpKind::And);
}
int b_umin(lua_State* L)
{
    return binop(L, OpKind::Min, true);
}
int b_umax(lua_State* L)
{
    return binop(L, OpKind::Max, true);
}
int b_or(lua_State* L)
{
    return binop(L, OpKind::Or);
}
int b_fma(lua_State* L)
{
    Value* a = toValueOrNull(L, 1);
    const Type* like = a ? &a->type : nullptr;
    Value* r = B(L).fma(toValue(L, 1, like), toValue(L, 2, like), toValue(L, 3, like));
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}
int b_select(lua_State* L)
{
    Value* a = toValueOrNull(L, 2);
    Value* b = toValueOrNull(L, 3);
    const Type* like = a ? &a->type : b ? &b->type : nullptr;
    Value* r = B(L).select(toValue(L, 1, nullptr), toValue(L, 2, like), toValue(L, 3, like));
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}
int b_cast(lua_State* L)
{
    return m_cast(L);
}
// jitkc.opaque(v): v unchanged, but the optimizer cannot see through it. Keeps a rounding step
// separate, e.g. f32 -> f16 after an fma, which the backend would otherwise fold into one
// v_fma_mixlo_f16 rounding (a different result in ~1 of 2000 near-halfway cases).
// jitkc.opaque(v, "s") keeps v in an SGPR ("=s,0"); jitkc.opaque(v, reg, false) drops the side effect
// (a movable empty asm: an optimization barrier the scheduler may still move).
int b_opaque(lua_State* L)
{
    std::string rc = luaL_optstring(L, 2, "v");
    bool se = lua_isnoneornil(L, 3) ? true : lua_toboolean(L, 3);
    Value* r = B(L).opaque(toValue(L, 1, nullptr), rc.size() == 1 ? rc[0] : '?', se);
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}
int b_bitcast(lua_State* L)
{
    return m_bitcast(L);
}
int b_splat(lua_State* L)
{
    Value* r = B(L).vecSplat(toValue(L, 1, nullptr),
                             static_cast<uint32_t>(intArg(L, 2, 1, kMaxLanes, "splat: lanes")));
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}
int b_vec(lua_State* L)
{
    int n = lua_gettop(L);
    std::vector<Value*> elems;
    Value* first = toValueOrNull(L, 1);
    for(int i = 1; i <= n; ++i)
        elems.push_back(toValue(L, i, first ? &first->type : nullptr));
    Value* r = B(L).vecBuild(elems);
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}
// jitkc.barrier([scope]): scope "all" (default) orders every address space; "lds" only orders LDS,
// which avoids the L0 invalidate a workgroup-scope acquire costs on gfx10+ in WGP mode; "wave"
// orders one wave's memory ops across its lanes (LDS exchange inside a wave), with no s_barrier.
int b_barrier(lua_State* L)
{
    std::string scope = luaL_optstring(L, 1, "all");
    if(scope == "wave")
    {
        B(L).waveBarrier();
        checkBuilder(L);
        return 0;
    }
    if(scope == "lds_nowait")
    {
        // s_barrier after an LDS-only wait (lgkmcnt / dscnt), no vmcnt: buffer/global->LDS DMA stays in
        // flight across it (CK Tile block_sync_lds). An empty asm with a memory
        // clobber on each side keeps the compiler from moving memory accesses across the barrier (the
        // s_barrier intrinsic does not touch memory). Targets without the back-off barrier (gfx906,
        // gfx908) still drain every counter before s_barrier: their hardware needs it.
        Builder& b = B(L);
        b.inlineAsm("", "~{memory}", Type::voidTy(), {}, true);
        emitWait(L, -1, 0, -1, -1);
        b.intrinsic("llvm.amdgcn.s.barrier", Type::voidTy(), {});
        b.inlineAsm("", "~{memory}", Type::voidTy(), {}, true);
        checkBuilder(L);
        return 0;
    }
    if(scope != "all" && scope != "lds")
        return luaL_error(
            L,
            "barrier: scope must be \"all\", \"lds\", \"lds_nowait\" or \"wave\" (got '%s')",
            scope.c_str());
    B(L).barrier(scope == "lds");
    checkBuilder(L);
    return 0;
}
int b_ret(lua_State* L)
{
    B(L).ret();
    checkBuilder(L);
    return 0;
}
// jitkc.lds(T, count [, {name = "..."}]): a static LDS array. Unnamed arrays are named by allocation order
// (__jitkc_lds_0, _1, ...), so where the call sits never changes the code object; a name gives a stable
// identity independent of the allocation order. Allowed anywhere, also inside if/for
// bodies and device functions: the array is static either way.
int b_lds(lua_State* L)
{
    Type t = parseTypeArg(L, 1);
    std::string name;
    if(!lua_isnoneornil(L, 3))
    {
        luaL_checktype(L, 3, LUA_TTABLE);
        lua_pushnil(L);
        while(lua_next(L, 3))
        {
            if(lua_type(L, -2) != LUA_TSTRING || std::strcmp(lua_tostring(L, -2), "name"))
                return luaL_error(L, "jitkc.lds: the only option is name");
            name = luaL_checkstring(L, -1);
            lua_pop(L, 1);
        }
    }
    Value* r = B(L).ldsAlloc(t.scalar, luaL_checkinteger(L, 2), name);
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}
int b_atomic_add(lua_State* L)
{
    Value* p = toValue(L, 1, nullptr);
    Type et = p->type.elementType();
    Value* r = B(L).atomicAdd(p, toValue(L, 2, &et));
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}
int b_intrinsic(lua_State* L)
{
    const char* name = luaL_checkstring(L, 1);
    // "{i32,i32}": a struct of N fields of one scalar type, returned to the kernel as vec<i32,N>.
    std::string rts = luaL_checkstring(L, 2);
    bool structResult = false;
    Type rt;
    if(!rts.empty() && rts.front() == '{' && rts.back() == '}')
    {
        std::vector<std::string> fs;
        std::string cur;
        for(char c : rts.substr(1, rts.size() - 2))
        {
            if(c == ' ')
                continue;
            if(c == ',')
                fs.push_back(cur), cur.clear();
            else
                cur += c;
        }
        fs.push_back(cur);
        auto s0 = parseType(fs[0]);
        for(const std::string& f : fs)
            if(fs.size() < 2 || !s0 || !s0->isScalar() || parseType(f) != s0)
                luaL_error(
                    L,
                    "intrinsic: struct result '%s' must list two or more fields of one scalar type",
                    rts.c_str());
        rt = Type::vectorTy(s0->scalar, static_cast<uint32_t>(fs.size()));
        structResult = true;
    }
    else
        rt = parseTypeArg(L, 2);
    std::vector<Value*> args;
    for(int i = 3; i <= lua_gettop(L); ++i)
        args.push_back(toValue(L, i, nullptr));
    Value* r = B(L).intrinsic(name, rt, args, structResult);
    checkBuilder(L);
    if(!r)
        return 0;
    pushValue(L, r);
    return 1;
}

// jitkc.buffer(ptr, bytes): a buffer resource over `bytes` bytes from a global pointer (records =
// bytes, raw addressing). Loads past the records read zero and stores past them are dropped, so
// padding and tile tails need no select or branch: pass an offset >= bytes (e.g. 0x7fffffff).
// The flags word (DWORD3) is the target table's buffer_rsrc_word3, as in std.buffer; the base
// must be wave-uniform. The constructor's spelling follows LLVM like std.buffer: .p1 with an i32
// record count up to LLVM 20, .p8.p1 with i64 from LLVM 21.
int b_buffer(lua_State* L)
{
    Builder& b = B(L);
    Value* p = toValue(L, 1, nullptr);
    if(!p->type.isPointer() || p->type.space != Space::Global)
        return luaL_error(
            L, "jitkc.buffer: expected a global pointer, got %s", p->type.str().c_str());
    Type i32 = Type::scalarTy(Scalar::I32);
    Value* bytes = toValue(L, 2, &i32);
    const desc::TargetInfo* ti = desc::findTarget(gen(L)->gc->target);
    if(!ti)
        return luaL_error(
            L, "jitkc.buffer: %s", desc::unknownTargetError(gen(L)->gc->target).c_str());
    bool p8 = gen(L)->gc->llvmVersion[0] >= 21;
    Type nt = Type::scalarTy(p8 ? Scalar::I64 : Scalar::I32);
    if(bytes->type != nt)
        bytes = b.cast(bytes, nt);
    Value* r
        = b.intrinsic(p8 ? "llvm.amdgcn.make.buffer.rsrc.p8.p1" : "llvm.amdgcn.make.buffer.rsrc.p1",
                      Type::pointerTy(Scalar::I8, Space::Buffer),
                      {p,
                       b.constInt(Type::scalarTy(Scalar::I16), 0),
                       bytes,
                       b.constInt(i32, ti->bufferRsrcWord3)});
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}

// jitkc.autovectorize(on): LLVM's SLP and loop vectorizers for this kernel (default on). Off keeps
// the kernel's own scalar/vector shapes and op order, e.g. when SLP packs per-channel fmas into
// vectors and so drags them across the kernel's sched.barrier fences.
int b_autovectorize(lua_State* L)
{
    B(L).kernel().autoVectorize = lua_toboolean(L, 1);
    return 0;
}

// jitkc.flat_workgroup_min(n): the minimum of the kernel's amdgpu-flat-work-group-size ("n,N" with N
// from launch.workgroup; default "N,N"). 1 <= n <= N. LLVM's occupancy and scheduling heuristics
// read the minimum, so it reaches the ISA.
int b_flat_workgroup_min(lua_State* L)
{
    lua_Integer n = luaL_checkinteger(L, 1);
    if(n < 1 || n > 1024)
        return luaL_error(
            L, "jitkc.flat_workgroup_min: n must be in [1, 1024], got %d", static_cast<int>(n));
    B(L).kernel().flatWorkgroupMin = static_cast<uint32_t>(n);
    return 0;
}

// jitkc.block_order(mode): "program" lays out an if's merge block and a loop's exit block after the
// body's blocks (source order, as clang emits them); "default" keeps jitkc's layout,
// where they come before the body. Changes the ISA, not the semantics.
int b_block_order(lua_State* L)
{
    std::string m = luaL_checkstring(L, 1);
    if(m != "program" && m != "default")
        return luaL_error(
            L, "jitkc.block_order: mode must be \"program\" or \"default\", got \"%s\"", m.c_str());
    B(L).kernel().programOrderBlocks = m == "program";
    return 0;
}

// jitkc.if_(cond, then_fn [, else_fn])
// local a, b = jitkc.if_(cond, function() return x, y end, function() return z, w end): an if with
// results (scf.if, the counterpart of for_'s iter_args). Both bodies return the same number of values,
// pairwise of one type (a number takes the other body's type); the call returns one value per pair, an
// if.end phi each, created in return order. Bodies that return nothing give a plain if.
int b_if(lua_State* L)
{
    Value* c = toValue(L, 1, nullptr);
    luaL_checktype(L, 2, LUA_TFUNCTION);
    const bool hasElse = !lua_isnoneornil(L, 3);
    if(hasElse)
        luaL_checktype(L, 3, LUA_TFUNCTION);
    lua_settop(L, 3);
    B(L).beginIf(c);
    checkBuilder(L);
    auto bodyLines = [&](int fn) {
        lua_Debug ar;
        lua_pushvalue(L, fn);
        lua_getinfo(L, ">S", &ar);
        return std::string(ar.short_src) + ":" + std::to_string(ar.linedefined) + "-"
               + std::to_string(ar.lastlinedefined);
    };
    auto bodies = [&] {
        return " (then body: " + bodyLines(2)
               + (hasElse ? ", else body: " + bodyLines(3) : std::string()) + ")";
    };
    const int top = lua_gettop(L);
    lua_pushvalue(L, 2);
    lua_call(L, 0, LUA_MULTRET);
    const int nThen = lua_gettop(L) - top;
    if(!hasElse)
    {
        for(int i = 1; i <= nThen; ++i)
            if(toValueOrNull(L, top + i))
                return luaL_error(L,
                                  "jitkc.if_: the then body returns %d value(s) but the if has no "
                                  "else body (an if with "
                                  "results takes one value from each body)%s",
                                  nThen,
                                  bodies().c_str());
        lua_settop(L, top);
        B(L).endIf();
        checkBuilder(L);
        return 0;
    }
    B(L).beginElse();
    checkBuilder(L);
    lua_pushvalue(L, 3);
    lua_call(L, 0, LUA_MULTRET);
    const int nElse = lua_gettop(L) - top - nThen;
    if(nThen == 0 && nElse == 0)
    {
        B(L).endIf();
        checkBuilder(L);
        return 0;
    }
    if(nThen != nElse)
        return luaL_error(L,
                          "jitkc.if_: the then body returns %d value(s) but the else body %d (one "
                          "value per result from "
                          "each body, in order)%s",
                          nThen,
                          nElse,
                          bodies().c_str());
    std::vector<Value*> tv(nThen), ev(nThen);
    for(int i = 0; i < nThen; ++i)
    {
        const int ti = top + 1 + i, ei = top + 1 + nThen + i;
        tv[i] = toValueOrNull(L, ti);
        ev[i] = toValueOrNull(L, ei);
        for(int side = 0; side < 2; ++side)
        {
            const int idx = side ? ei : ti;
            Value*& mine = side ? ev[i] : tv[i];
            Value* other = side ? tv[i] : ev[i];
            if(mine)
                continue;
            if(lua_type(L, idx) != LUA_TNUMBER && !lua_isboolean(L, idx))
                return luaL_error(
                    L,
                    "jitkc.if_: the %s body's return value #%d is a %s, not a device value%s",
                    side ? "else" : "then",
                    i + 1,
                    luaL_typename(L, idx),
                    bodies().c_str());
            if(!other && !lua_isboolean(L, idx))
                return luaL_error(
                    L,
                    "jitkc.if_: result #%d is a number in both bodies; a number has no "
                    "type (use jitkc.const(T, v))%s",
                    i + 1,
                    bodies().c_str());
        }
        // A number (or boolean) takes the other body's type; a boolean alone is i1.
        if(!tv[i])
            tv[i] = toValue(L, ti, ev[i] ? &ev[i]->type : nullptr);
        if(!ev[i])
            ev[i] = toValue(L, ei, &tv[i]->type);
    }
    lua_settop(L, top);
    std::vector<Value*> results = B(L).endIf(tv, ev);
    if(!B(L).ok())
        return luaL_error(L, "%s%s", B(L).error().c_str(), bodies().c_str());
    luaL_checkstack(L, static_cast<int>(results.size()), "jitkc.if_: too many results");
    for(Value* r : results)
        pushValue(L, r);
    return static_cast<int>(results.size());
}

// jitkc.for_(lo, hi, step, function(i) ... end): device loop, i from lo while i < hi.
// jitkc.for_(lo, hi, step, {init1, init2, ...}, function(i, c1, c2, ...) ... return n1, n2, ... end)
//   -> f1, f2, ...: explicit loop-carried values (iter_args, as MLIR's scf.for). The body gets the
//   current values and returns the next ones; the call returns the values after the last iteration
//   (the inits when the loop runs zero times). Each carried value is one header phi, created in the
//   order of the init table, right after the induction variable's.
int b_for(lua_State* L)
{
    Value* lo = toValueOrNull(L, 1);
    Value* hi = toValueOrNull(L, 2);
    const Type* like = lo ? &lo->type : hi ? &hi->type : nullptr;
    Value* vlo = toValue(L, 1, like);
    Value* vhi = toValue(L, 2, like);
    Value* vst = toValue(L, 3, like);
    if(!lua_istable(L, 4))
    {
        luaL_checktype(L, 4, LUA_TFUNCTION);
        Value* iv = B(L).beginFor(vlo, vhi, vst);
        checkBuilder(L);
        lua_pushvalue(L, 4);
        pushValue(L, iv);
        lua_call(L, 1, 0);
        B(L).endFor();
        checkBuilder(L);
        return 0;
    }
    if(!lua_isfunction(L, 5))
        return luaL_error(
            L,
            "jitkc.for_: with an iter_args table (argument 4), argument 5 must be the "
            "body function, got %s",
            luaL_typename(L, 5));
    const lua_Integer n = luaL_len(L, 4);
    if(n < 1 || n > 4096)
        return luaL_error(L,
                          "jitkc.for_: the iter_args table must hold 1..4096 device values, got %d",
                          static_cast<int>(n));
    std::vector<Value*> inits;
    for(lua_Integer i = 1; i <= n; ++i)
    {
        lua_geti(L, 4, i);
        Value* x = toValueOrNull(L, -1);
        if(!x)
            return luaL_error(L,
                              "jitkc.for_: iter_args init #%d must be a device value (got %s; a "
                              "number has no type: use jitkc.const(T, n))",
                              static_cast<int>(i),
                              luaL_typename(L, -1));
        lua_pop(L, 1);
        inits.push_back(x);
    }
    std::vector<Value*> carried;
    Value* iv = B(L).beginFor(vlo, vhi, vst, inits, &carried);
    checkBuilder(L);
    const int top = lua_gettop(L);
    luaL_checkstack(L, static_cast<int>(carried.size()) + 2, "jitkc.for_: too many carried values");
    lua_pushvalue(L, 5);
    pushValue(L, iv);
    for(Value* c : carried)
        pushValue(L, c);
    lua_call(L, 1 + static_cast<int>(carried.size()), LUA_MULTRET);
    const int nret = lua_gettop(L) - top;
    std::vector<Value*> yields;
    for(int i = 1; i <= nret; ++i)
    {
        const int idx = top + i;
        Value* y = toValueOrNull(L, idx);
        if(!y && lua_isnumber(L, idx) && static_cast<size_t>(i) <= carried.size())
            y = toValue(L, idx, &carried[i - 1]->type); // a number takes its carried value's type
        if(!y)
            return luaL_error(L,
                              "jitkc.for_: the body's return value #%d is a %s, not a device value",
                              i,
                              luaL_typename(L, idx));
        yields.push_back(y);
    }
    lua_settop(L, top);
    std::vector<Value*> results = B(L).endFor(yields);
    if(!B(L).ok())
    {
        lua_Debug ar;
        lua_pushvalue(L, 5);
        lua_getinfo(L, ">S", &ar);
        return luaL_error(L,
                          "%s (loop body: %s:%d-%d)",
                          B(L).error().c_str(),
                          ar.short_src,
                          ar.linedefined,
                          ar.lastlinedefined);
    }
    luaL_checkstack(L, static_cast<int>(results.size()), "jitkc.for_: too many carried values");
    for(Value* r : results)
        pushValue(L, r);
    return static_cast<int>(results.size());
}

// jitkc.var(type [, init]) -> mutable device variable with :get() / :set(v)
int b_var(lua_State* L)
{
    Type t = parseTypeArg(L, 1);
    Value* p = B(L).varAlloc(t);
    checkBuilder(L);
    if(!lua_isnoneornil(L, 2))
    {
        Value* init = toValue(L, 2, &t);
        B(L).store(p, init);
        checkBuilder(L);
    }
    auto** ud = static_cast<Value**>(lua_newuserdatauv(L, sizeof(Value*), 0));
    *ud = p;
    luaL_setmetatable(L, kVarMT);
    return 1;
}
Value* varPtr(lua_State* L)
{
    return *static_cast<Value**>(luaL_checkudata(L, 1, kVarMT));
}
int v_get(lua_State* L)
{
    Value* p = varPtr(L);
    Type t
        = p->type.lanes > 1 ? Type::vectorTy(p->type.scalar, p->type.lanes) : p->type.elementType();
    Value* r = B(L).load(p, t);
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}
int v_set(lua_State* L)
{
    Value* p = varPtr(L);
    Type t
        = p->type.lanes > 1 ? Type::vectorTy(p->type.scalar, p->type.lanes) : p->type.elementType();
    B(L).store(p, toValue(L, 2, &t));
    checkBuilder(L);
    return 0;
}

// jitkc.prologue(name, v, {coord = value, ...} [, valid]) / jitkc.epilogue(...): fusion hook points
// declared in the descriptor. Identity when no fusion is attached.
int hookCall(lua_State* L)
{
    const char* name = luaL_checkstring(L, 1);
    if(B(L).currentFunc() != kFuncKernel)
        return luaL_error(L,
                          "hook '%s': fusion hooks are kernel-level (their operands are kernel "
                          "params); call the hook in the "
                          "kernel on the value a device function returns",
                          name);
    Value* v = toValue(L, 2, nullptr);
    luaL_checktype(L, 3, LUA_TTABLE);
    std::map<std::string, Value*> coords;
    lua_pushnil(L);
    while(lua_next(L, 3) != 0)
    {
        if(lua_type(L, -2) != LUA_TSTRING)
            return luaL_error(L, "hook '%s': coordinates must be a table keyed by name", name);
        std::string key = lua_tostring(L, -2);
        Type i32 = Type::scalarTy(Scalar::I32);
        coords[key] = toValue(L, -1, &i32);
        lua_pop(L, 1);
    }
    Value* valid = lua_isnoneornil(L, 4) ? nullptr : toValue(L, 4, nullptr);
    Value* r = gen(L)->gc->hook(name, v, coords, valid);
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}

// jitkc.epilogue(name, v, coords [, valid]) -> v', contrib. contrib lists the terminal reductions the fusion
// request asks for at this hook, as {value, op, axes, output} entries the block reduces over its own layout
// The fusion request format (v0) has no terminal reductions, so contrib is always empty
// until the request format gains them (fusion v1, a user decision).
int hookEpilogue(lua_State* L)
{
    hookCall(L);
    lua_newtable(L);
    return 2;
}

// jitkc.hooks() -> the descriptor's fusion hooks, in declaration order and by name:
// {name, kind = "prologue"|"epilogue", param, coords = {...}, vector_axis, compute, requested, reduce = {}}.
// requested: this compile's fusion request attaches a chain to the hook. A block checks that the hook
// it was given exists (fail closed) and skips work nobody asked for.
int b_hooks(lua_State* L)
{
    GenContext* gc = gen(L)->gc;
    lua_newtable(L);
    if(!gc->hookDecls)
        return 1;
    int i = 0;
    for(const fusion::HookDecl& h : *gc->hookDecls)
    {
        lua_newtable(L);
        lua_pushstring(L, h.name.c_str());
        lua_setfield(L, -2, "name");
        lua_pushstring(L, h.prologue ? "prologue" : "epilogue");
        lua_setfield(L, -2, "kind");
        lua_pushstring(L, h.param.c_str());
        lua_setfield(L, -2, "param");
        lua_newtable(L);
        for(size_t c = 0; c < h.coords.size(); ++c)
        {
            lua_pushstring(L, h.coords[c].c_str());
            lua_rawseti(L, -2, static_cast<lua_Integer>(c + 1));
        }
        lua_setfield(L, -2, "coords");
        if(!h.vectorAxis.empty())
        {
            lua_pushstring(L, h.vectorAxis.c_str());
            lua_setfield(L, -2, "vector_axis");
        }
        lua_pushstring(L, scalarName(h.compute));
        lua_setfield(L, -2, "compute");
        bool requested = false;
        if(gc->fusionRequest)
            if(auto it = gc->fusionRequest->hooks.find(h.name);
               it != gc->fusionRequest->hooks.end())
                requested = !it->second.empty();
        lua_pushboolean(L, requested);
        lua_setfield(L, -2, "requested");
        lua_newtable(L); // terminal reductions: none in fusion v0
        lua_setfield(L, -2, "reduce");
        lua_pushvalue(L, -1);
        lua_rawseti(L, -3, ++i);
        lua_setfield(L, -2, h.name.c_str());
    }
    return 1;
}

// Function attributes reach LLVM's AMDGPU backend unparsed, where a bad value ends in a fatal
// error, and some target features (other ISA generations, wave size) select instructions the target
// cannot encode, which crashes the backend (RFC 0023 A3). So the values are checked here:
//  - amdgpu-* values are integers, integer pairs/lists, or true/false;
//  - amdgpu-flat-work-group-size is owned by the descriptor's launch.workgroup;
//  - target-features is limited to codegen modes that exist on every target in the table.
std::string checkFnAttr(const std::string& key, const std::string& val)
{
    if(key == "target-features")
    {
        static const char* allowed[]
            = {"cumode", "real-true16", "unaligned-access-mode", "precise-memory"};
        size_t pos = 0;
        while(pos <= val.size())
        {
            size_t comma = val.find(',', pos);
            std::string f
                = val.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            bool ok = f.size() > 1 && (f[0] == '+' || f[0] == '-');
            if(ok)
            {
                ok = false;
                for(const char* a : allowed)
                    ok |= f.compare(1, std::string::npos, a) == 0;
            }
            if(!ok)
                return "target-features entry '" + f
                       + "' is not allowed (allowed: +/-cumode, +/-real-true16, "
                         "+/-unaligned-access-mode, "
                         "+/-precise-memory; wave size and ISA come from the target)";
            if(comma == std::string::npos)
                break;
            pos = comma + 1;
        }
        return {};
    }
    if(key == "amdgpu-flat-work-group-size")
        return "amdgpu-flat-work-group-size is set from the descriptor's launch.workgroup";
    // String-valued keys take one of a fixed set of values.
    if(key == "amdgpu-sched-strategy")
    {
        static const char* allowed[] = {"max-ilp",
                                        "max-memory-clause",
                                        "iterative-ilp",
                                        "iterative-minreg",
                                        "iterative-maxocc"};
        for(const char* a : allowed)
            if(val == a)
                return {};
        return "amdgpu-sched-strategy value '" + val
               + "' is not allowed (allowed: max-ilp, max-memory-clause, iterative-ilp, "
                 "iterative-minreg, "
                 "iterative-maxocc)";
    }
    if(key == "denormal-fp-math" || key == "denormal-fp-math-f32")
    {
        // "<output>" or "<output>,<input>", each one of LLVM's DenormalMode kinds.
        auto kind = [](const std::string& k) {
            return k == "ieee" || k == "preserve-sign" || k == "positive-zero" || k == "dynamic";
        };
        size_t comma = val.find(',');
        bool ok = comma == std::string::npos
                      ? kind(val)
                      : kind(val.substr(0, comma)) && kind(val.substr(comma + 1));
        if(!ok)
            return key + " value '" + val
                   + "' must be <mode> or <mode>,<mode> with mode one of ieee, preserve-sign, "
                     "positive-zero, dynamic";
        return {};
    }
    if(val == "true" || val == "false")
        return {};
    bool digit = false;
    for(size_t i = 0; i < val.size(); ++i)
    {
        char c = val[i];
        if(c >= '0' && c <= '9')
            digit = true;
        else if(c != ',' || !digit || i + 1 == val.size())
            return key + " value '" + val
                   + "' must be an integer, a comma-separated integer list, or true/false";
        else
            digit = false;
        if(i > 40)
            return key + " value is too long";
    }
    if(!digit)
        return key + " value '" + val
               + "' must be an integer, a comma-separated integer list, or true/false";
    // A register budget of 0 crashes LLVM's register allocator on gfx908; small budgets
    // fail cleanly ("ran out of registers").
    if((key == "amdgpu-num-vgpr" || key == "amdgpu-num-sgpr")
       && std::strtoll(val.c_str(), nullptr, 10) == 0)
        return key + " value '" + val + "': a kernel needs registers (use 1 or more)";
    return {};
}

// jitkc.fn_attr(key, value): adds an LLVM function attribute to the kernel, e.g.
// jitkc.fn_attr("amdgpu-waves-per-eu", "2,2") or jitkc.fn_attr("target-features", "+cumode").
// Only "amdgpu-*" keys, "target-features" and the denormal modes ("denormal-fp-math",
// "denormal-fp-math-f32", e.g. "preserve-sign,preserve-sign" for FlyDSL's DAZ) are accepted.
int b_fn_attr(lua_State* L)
{
    std::string key = luaL_checkstring(L, 1);
    std::string val = luaL_checkstring(L, 2);
    if(key.rfind("amdgpu-", 0) != 0 && key != "target-features" && key != "denormal-fp-math"
       && key != "denormal-fp-math-f32")
        return luaL_error(
            L,
            "fn_attr: key must start with 'amdgpu-' or be 'target-features', 'denormal-fp-math' or "
            "'denormal-fp-math-f32' (got '%s')",
            key.c_str());
    if(auto e = checkFnAttr(key, val); !e.empty())
        return luaL_error(L, "fn_attr: %s", e.c_str());
    B(L).kernel().fnAttrs.emplace_back(key, val);
    return 0;
}

// jitkc.fast_math(flags, fn): runs fn with LLVM fast-math flags on every float op it builds.
// flags: "fast" (all), or a comma list of reassoc, nnan, ninf, nsz, arcp, contract, afn.
// For ports whose original sets them (FlyDSL's fastmath=fast reductions): the backend then
// reassociates exactly as it does for the original.
int b_fast_math(lua_State* L)
{
    std::string spec = luaL_checkstring(L, 1);
    luaL_checktype(L, 2, LUA_TFUNCTION);
    uint8_t f = 0;
    size_t pos = 0;
    while(pos <= spec.size())
    {
        size_t c = spec.find(',', pos);
        std::string t = spec.substr(pos, c == std::string::npos ? std::string::npos : c - pos);
        if(t == "fast")
            f |= 127;
        else if(t == "reassoc")
            f |= 1;
        else if(t == "nnan")
            f |= 2;
        else if(t == "ninf")
            f |= 4;
        else if(t == "nsz")
            f |= 8;
        else if(t == "arcp")
            f |= 16;
        else if(t == "contract")
            f |= 32;
        else if(t == "afn")
            f |= 64;
        else if(!t.empty())
            return luaL_error(L, "fast_math: unknown flag '%s'", t.c_str());
        if(c == std::string::npos)
            break;
        pos = c + 1;
    }
    uint8_t saved = B(L).fastMath();
    B(L).setFastMath(f);
    lua_pushvalue(L, 2);
    lua_call(L, 0, LUA_MULTRET);
    B(L).setFastMath(saved);
    return lua_gettop(L) - 2;
}

// jitkc.ir_flags(flags, fn): runs fn with LLVM poison-generating flags on the ops it builds, like
// jitkc.fast_math for floats. flags: a comma list of nsw, nuw (integer add/sub/mul/shl) and inbounds
// (address arithmetic of p:at / p[i] / p:load / p:store), or "" for none. Use them where the index
// arithmetic cannot wrap and the addresses stay in bounds: wrap flags let LLVM widen and
// strength-reduce loop indices, so they reach the ISA. Returns fn's results.
int b_ir_flags(lua_State* L)
{
    std::string spec = luaL_checkstring(L, 1);
    luaL_checktype(L, 2, LUA_TFUNCTION);
    uint8_t f = 0;
    size_t pos = 0;
    while(pos <= spec.size())
    {
        size_t c = spec.find(',', pos);
        std::string t = spec.substr(pos, c == std::string::npos ? std::string::npos : c - pos);
        if(t == "nsw")
            f |= 1;
        else if(t == "nuw")
            f |= 2;
        else if(t == "inbounds")
            f |= 4;
        else if(t == "volatile")
            f |= 8;
        else if(t == "nontemporal")
            f |= 16;
        else if(!t.empty())
            return luaL_error(
                L,
                "ir_flags: unknown flag '%s' (nsw, nuw, inbounds, volatile, nontemporal)",
                t.c_str());
        if(c == std::string::npos)
            break;
        pos = c + 1;
    }
    uint8_t saved = B(L).irFlags();
    B(L).setIrFlags(f);
    lua_pushvalue(L, 2);
    lua_call(L, 0, LUA_MULTRET);
    B(L).setIrFlags(saved);
    return lua_gettop(L) - 2;
}

// jitkc.llvm_option(name, value): an LLVM backend option for this kernel's code generation, e.g.
// jitkc.llvm_option("enable-post-misched", "false") -- what FlyDSL's per-kernel llvm_options set.
// Applied (as -name=value) to this compile's backend only.
int b_llvm_option(lua_State* L)
{
    std::string name = luaL_checkstring(L, 1);
    std::string val = luaL_checkstring(L, 2);
    // An explicit allow-list, not arbitrary -mllvm strings: LLVM's options are process-global and
    // an option can change any later stage of code generation (RFC 0023 A3).
    // Each row is an option a port needs and the values it may take.
    struct Allowed
    {
        const char* name;
        std::initializer_list<const char*> values;
    };
    static const Allowed allowed[] = {
        // FlyDSL's per-kernel llvm_options (RDNA prefill / decode, backward dQ / dK/dV).
        {"enable-post-misched", {"true", "false"}},
        {"lsr-drop-solution", {"true", "false"}},
        {"amdgpu-use-amdgpu-trackers", {"true", "false"}},
        // MFMAs in VGPR form, for kernels that allow zero AGPRs ("amdgpu-agpr-alloc"="0,0").
        {"amdgpu-mfma-vgpr-form", {"true", "false"}},
    };
    const Allowed* row = nullptr;
    for(const Allowed& a : allowed)
        if(name == a.name)
            row = &a;
    if(!row)
    {
        std::string names;
        for(const Allowed& a : allowed)
            names += std::string(names.empty() ? "" : ", ") + a.name;
        return luaL_error(L,
                          "llvm_option: '%s' is not an allowed option (allowed: %s)",
                          name.c_str(),
                          names.c_str());
    }
    bool okVal = false;
    for(const char* v : row->values)
        okVal |= val == v;
    if(!okVal)
        return luaL_error(
            L, "llvm_option: value '%s' is not allowed for '%s'", val.c_str(), name.c_str());
    B(L).kernel().llvmOptions.push_back("-" + name + "=" + val);
    return 0;
}

// jitkc.symbol(name): the kernel's symbol for this knob vector, overriding the descriptor's entry
// (a family whose original names its kernels per variant, e.g. FlyDSL's f32 twins).
int b_symbol(lua_State* L)
{
    std::string name = luaL_checkstring(L, 1);
    if(name.empty())
        return luaL_error(L, "symbol: empty name");
    B(L).kernel().name = name;
    return 0;
}

// jitkc.require(cond, msg): compile-time rejection of an unsupported knob combination.
int b_require(lua_State* L)
{
    if(!lua_toboolean(L, 1))
        return luaL_error(L, "unsupported: %s", luaL_optstring(L, 2, "requirement failed"));
    return 0;
}

// jitkc.import("std.wmma"): runs a module (once per compile) and returns the table it returns. The
// compiler resolved and read every literally named module before the kernel ran
// (core/modules.h); this only runs that snapshot, so kernels never touch files. A module sees
// the base library, `jitkc`, `target` and print, but not params or knobs: it gets what it needs as
// arguments. Its globals are private to it.
int b_import(lua_State* L)
{
    std::string name = luaL_checkstring(L, 1);
    if(name == "std") // the library's own table: std/version.lua (VERSION, MAJOR, pin, at_least)
        name = "std.version";
    LuaGen* g = gen(L);
    lua_getfield(L, LUA_REGISTRYINDEX, "jitkc.modules");
    int cache = lua_gettop(L);
    if(lua_getfield(L, cache, name.c_str()) == LUA_TTABLE)
        return 1;
    lua_pop(L, 1);
    for(const std::string& n : g->importing)
        if(n == name)
        {
            std::string chain;
            for(const std::string& m : g->importing)
                chain += m + " -> ";
            return luaL_error(L, "jitkc.import: import cycle: %s%s", chain.c_str(), name.c_str());
        }
    if(!validModuleName(name))
        return luaL_error(
            L,
            "jitkc.import: '%s' is not a module name (dotted identifiers, e.g. \"std.wmma\")",
            name.c_str());
    const ModuleSet* ms = g->gc->modules;
    if(ms)
        if(auto it = ms->missing.find(name); it != ms->missing.end())
            return luaL_error(L,
                              "jitkc.import: module '%s' not found (searched: %s)",
                              name.c_str(),
                              it->second.c_str());
    const Module* mp = nullptr;
    if(ms)
        if(auto it = ms->found.find(name); it != ms->found.end())
            mp = &it->second;
    if(!mp)
        return luaL_error(
            L,
            "jitkc.import: module '%s' was not named by a string literal: write "
            "jitkc.import(\"%s\") "
            "(the "
            "compiler finds imports before the kernel runs, to put their text in the cache key)",
            name.c_str(),
            name.c_str());
    const Module& m = *mp;
    std::string chunk = "@" + m.chunk;
    if(luaL_loadbuffer(L, m.text.data(), m.text.size(), chunk.c_str()) != LUA_OK)
        return luaL_error(L, "jitkc.import: %s", lua_tostring(L, -1));
    // _ENV of the module: a private table that falls back to the module base environment.
    lua_newtable(L);
    lua_newtable(L);
    lua_getfield(L, LUA_REGISTRYINDEX, "jitkc.modbase");
    lua_setfield(L, -2, "__index");
    lua_setmetatable(L, -2);
    lua_setupvalue(L, -2, 1);
    g->importing.push_back(name);
    lua_call(L, 0, 1);
    g->importing.pop_back();
    if(!lua_istable(L, -1))
        return luaL_error(L,
                          "jitkc.import: module '%s' (%s) must return a table, got %s",
                          name.c_str(),
                          m.chunk.c_str(),
                          luaL_typename(L, -1));
    lua_pushvalue(L, -1);
    lua_setfield(L, cache, name.c_str());
    return 1;
}

// jitkc.llvm_version() -> major, minor, patch of the LLVM that compiles the kernel. For choosing
// between intrinsic spellings that changed across LLVM releases (std.wmma does).
int b_llvm_version(lua_State* L)
{
    const int* v = gen(L)->gc->llvmVersion;
    lua_pushinteger(L, v[0]);
    lua_pushinteger(L, v[1]);
    lua_pushinteger(L, v[2]);
    return 3;
}

// ---- language features std builds on

const char* kFuncMT = "jitkc.Func";

// Calls device function `fi` with the Lua arguments from index `first` on; pushes its results.
int callFunc(lua_State* L, int fi, int first)
{
    const Function& fn = *B(L).kernel().funcs[fi];
    std::vector<Value*> args;
    const int top = lua_gettop(L);
    for(int i = first; i <= top; ++i)
    {
        const size_t pi = static_cast<size_t>(i - first);
        args.push_back(toValue(L, i, pi < fn.params.size() ? &fn.params[pi]->type : nullptr));
    }
    std::vector<Value*> rs = B(L).call(fi, args);
    checkBuilder(L);
    luaL_checkstack(L, static_cast<int>(rs.size()), "call: too many results");
    for(Value* r : rs)
        pushValue(L, r);
    return static_cast<int>(rs.size());
}
int func_call(lua_State* L) // f(args...)
{
    int fi = *static_cast<int*>(luaL_checkudata(L, 1, kFuncMT));
    return callFunc(L, fi, 2);
}
int func_tostring(lua_State* L)
{
    int fi = *static_cast<int*>(luaL_checkudata(L, 1, kFuncMT));
    lua_pushfstring(L, "<device function %s>", B(L).kernel().funcs[fi]->name.c_str());
    return 1;
}

// jitkc.func{name = "step", params = {"vec<f32,16>", "f32"}, results = {"vec<f32,16>"}, inline = false,
//          body = function(acc, x) ... return acc2 end} -> f; call it as f(acc, x) or jitkc.call(f, acc, x).
// The body runs once, now, building one internal LLVM function (noinline unless inline = true), so a
// large block used many times is emitted once (op cap, compile time). Inside the body only the
// parameters, constants and LDS arrays are visible: kernel params and kernel values are passed in.
int b_func(lua_State* L)
{
    luaL_checktype(L, 1, LUA_TTABLE);
    lua_pushnil(L);
    while(lua_next(L, 1))
    {
        static const char* keys[] = {"name", "params", "results", "inline", "body"};
        bool known = false;
        if(lua_type(L, -2) == LUA_TSTRING)
            for(const char* k : keys)
                known |= !std::strcmp(lua_tostring(L, -2), k);
        if(!known)
            return luaL_error(
                L,
                "jitkc.func: unknown option '%s' (name, params, results, inline, body)",
                lua_type(L, -2) == LUA_TSTRING ? lua_tostring(L, -2) : "?");
        lua_pop(L, 1);
    }
    lua_getfield(L, 1, "name");
    std::string name = luaL_checkstring(L, -1);
    lua_pop(L, 1);
    auto types = [&](const char* key) {
        std::vector<Type> ts;
        lua_getfield(L, 1, key);
        if(!lua_isnil(L, -1))
        {
            luaL_checktype(L, -1, LUA_TTABLE);
            for(lua_Integer i = 1; i <= luaL_len(L, -1); ++i)
            {
                lua_geti(L, -1, i);
                ts.push_back(parseTypeArg(L, -1));
                lua_pop(L, 1);
            }
        }
        lua_pop(L, 1);
        return ts;
    };
    std::vector<Type> params = types("params"), results = types("results");
    lua_getfield(L, 1, "inline");
    const bool alwaysInline = lua_toboolean(L, -1);
    lua_pop(L, 1);
    lua_getfield(L, 1, "body");
    luaL_checktype(L, -1, LUA_TFUNCTION);
    const int body = lua_gettop(L);
    std::vector<Value*> ps = B(L).beginFunc(name, params, results, alwaysInline);
    checkBuilder(L);
    const int top = lua_gettop(L);
    luaL_checkstack(L, static_cast<int>(ps.size()) + 2, "jitkc.func: too many parameters");
    lua_pushvalue(L, body);
    for(Value* v : ps)
        pushValue(L, v);
    lua_call(L, static_cast<int>(ps.size()), LUA_MULTRET);
    std::vector<Value*> rs;
    for(int i = top + 1; i <= lua_gettop(L); ++i)
    {
        const size_t ri = static_cast<size_t>(i - top - 1);
        Value* v = toValueOrNull(L, i);
        if(!v && lua_isnumber(L, i) && ri < results.size())
            v = toValue(L, i, &results[ri]);
        if(!v)
            return luaL_error(L,
                              "jitkc.func '%s': return value #%d is a %s, not a device value",
                              name.c_str(),
                              static_cast<int>(ri + 1),
                              luaL_typename(L, i));
        rs.push_back(v);
    }
    lua_settop(L, top);
    int fi = B(L).endFunc(rs);
    if(!B(L).ok())
    {
        lua_Debug ar;
        lua_pushvalue(L, body);
        lua_getinfo(L, ">S", &ar);
        return luaL_error(L,
                          "%s (function body: %s:%d-%d)",
                          B(L).error().c_str(),
                          ar.short_src,
                          ar.linedefined,
                          ar.lastlinedefined);
    }
    *static_cast<int*>(lua_newuserdatauv(L, sizeof(int), 0)) = fi;
    luaL_setmetatable(L, kFuncMT);
    return 1;
}

// jitkc.call(f, args...): call a jitkc.func handle (the same as f(args...)).
int b_call_any(lua_State* L)
{
    if(int* fi = static_cast<int*>(luaL_testudata(L, 1, kFuncMT)))
        return callFunc(L, *fi, 2);
    return luaL_error(
        L,
        "jitkc.call: the first argument must be a jitkc.func handle, got a %s (kernels "
        "contain no LLVM IR text)",
        luaL_typename(L, 1));
}

// jitkc.has(feature) -> boolean: whether this compiler has a language feature, so std chooses a path at
// compile time. Unknown names are false (a newer std can probe features an older
// compiler lacks).
int b_has(lua_State* L)
{
    static const char* features[]
        = {"iter_args",
           "atomics",
           "fence",
           "atomic_load_store",
           "repeat_until",
           "wait",
           "lds_nowait",
           "asm",
           "shuffle",
           "fcmp",
           "trunc",
           "alias",
           "umin",
           "umax",
           "param_facts",
           "struct_intrinsics",
           "gep",
           // LDS names, device functions, schedule regions, hooks, notes, std import
           "lds_name",
           "lds_anywhere",
           "func",
           "schedule",
           "setprio",
           "hooks",
           "epilogue_contrib",
           "uniform",
           "assume",
           "load_range",
           "num_groups",
           "note",
           "std_import",
           "has",
           // if_ with results, multi-result inline asm
           "if_results",
           "asm_multi"};
    const std::string f = luaL_checkstring(L, 1);
    bool on = false;
    for(const char* x : features)
        on |= f == x;
    lua_pushboolean(L, on);
    return 1;
}

// jitkc.uniform(v): v's value in the wave's first active lane (llvm.amdgcn.readfirstlane), so LLVM keeps it
// (and what is built from it, e.g. a buffer resource from a device-side table entry) in SGPRs. The
// kernel promises v is wave-uniform; if it is not, every lane gets the first lane's value.
int b_uniform(lua_State* L)
{
    Value* v = checkValue(L, 1, "jitkc.uniform");
    const Type& t = v->type;
    std::string suffix;
    if(t.isScalar() && t.scalar != Scalar::I1)
        suffix = std::string(".") + scalarName(t.scalar);
    else if(t.isPointer() && t.lanes == 1)
        suffix = ".p" + std::to_string(static_cast<int>(t.space));
    else
        return luaL_error(
            L, "jitkc.uniform: expects a scalar (not i1) or a pointer, got %s", t.str().c_str());
    Value* r = B(L).intrinsic("llvm.amdgcn.readfirstlane" + suffix, t, {v});
    checkBuilder(L);
    pushValue(L, r);
    return 1;
}

// jitkc.assume(cond): llvm.assume(cond) -- a fact the optimizer may use (a false one is undefined behavior).
int b_assume(lua_State* L)
{
    Value* c = toValue(L, 1, nullptr);
    if(c->type != Type::scalarTy(Scalar::I1))
        return luaL_error(
            L, "jitkc.assume: expects an i1 condition, got %s", c->type.str().c_str());
    B(L).intrinsic("llvm.assume", Type::voidTy(), {c});
    checkBuilder(L);
    return 0;
}

// jitkc.num_groups(d) -> i32: the number of workgroups of the dispatch in dimension d, from the hidden kernel
// argument hidden_block_count_{x,y,z} (code object v5+: implicit argument offsets 0, 4, 8), which the
// runtime fills; no division of the dispatch packet's grid size. Range [1, 2^31 - 1].
int b_num_groups(lua_State* L)
{
    const int d = static_cast<int>(intArg(L, 1, 0, 2, "num_groups: dim", 0));
    Builder& b = B(L);
    const Type i32 = Type::scalarTy(Scalar::I32);
    Value* p = b.intrinsic(
        "llvm.amdgcn.implicitarg.ptr", Type::pointerTy(Scalar::I32, Space::Constant), {});
    Value* at = b.ptrAdd(p, b.constInt(i32, d));
    MemAttrs m;
    m.md = MdInvariantLoad;
    Value* r = b.load(at, i32, 4, m);
    checkBuilder(L);
    Op* op = b.kernel().ops.back().get();
    op->hasRange = true;
    op->rangeLo = 1;
    op->rangeHi = 0x7fffffff;
    pushValue(L, r);
    return 1;
}

// JSON text of a Lua value for jitkc.note: a sequence becomes an array, a table with string keys an object
// (keys sorted), numbers / booleans / strings as themselves. Deterministic.
nlohmann::json noteJson(lua_State* L, int idx, int depth)
{
    idx = lua_absindex(L, idx);
    if(depth > 32)
        luaL_error(L, "jitkc.note: value nests deeper than 32 levels");
    switch(lua_type(L, idx))
    {
    case LUA_TBOOLEAN:
        return nlohmann::json(static_cast<bool>(lua_toboolean(L, idx)));
    case LUA_TSTRING:
        return nlohmann::json(std::string(lua_tostring(L, idx)));
    case LUA_TNUMBER:
        if(lua_isinteger(L, idx))
            return nlohmann::json(static_cast<int64_t>(lua_tointeger(L, idx)));
        if(!std::isfinite(lua_tonumber(L, idx)))
            luaL_error(L, "jitkc.note: numbers must be finite");
        return nlohmann::json(lua_tonumber(L, idx));
    case LUA_TTABLE:
    {
        const lua_Integer n = luaL_len(L, idx);
        size_t count = 0;
        bool strKeys = true;
        lua_pushnil(L);
        while(lua_next(L, idx))
        {
            ++count;
            strKeys &= lua_type(L, -2) == LUA_TSTRING;
            lua_pop(L, 1);
        }
        if(count == static_cast<size_t>(n))
        {
            nlohmann::json a = nlohmann::json::array();
            for(lua_Integer i = 1; i <= n; ++i)
            {
                lua_geti(L, idx, i);
                a.push_back(noteJson(L, -1, depth + 1));
                lua_pop(L, 1);
            }
            return a;
        }
        if(!strKeys)
            luaL_error(
                L,
                "jitkc.note: a table must be a sequence (array) or have only string keys (object)");
        nlohmann::json o = nlohmann::json::object();
        lua_pushnil(L);
        while(lua_next(L, idx))
        {
            o[lua_tostring(L, -2)] = noteJson(L, -1, depth + 1);
            lua_pop(L, 1);
        }
        return o;
    }
    default:
        luaL_error(L, "jitkc.note: cannot write a %s value", luaL_typename(L, idx));
    }
    return {};
}

// jitkc.note(key, value): an artifact note, written to the artifact metadata's "notes" object under key.
// value is a JSON text (string) or a Lua value (table / number / boolean). The compiler never reads notes;
// std publishes layouts and lane maps there for visualization tools. One note per key; 1 MiB in total.
int b_note(lua_State* L)
{
    const std::string key = luaL_checkstring(L, 1);
    bool okKey = !key.empty() && key.size() <= 128;
    for(char c : key)
        okKey &= std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.' || c == '-'
                 || c == ':' || c == '/';
    if(!okKey)
        return luaL_error(
            L,
            "jitkc.note: key '%s' must be 1-128 characters of letters, digits and _ . - : /",
            key.c_str());
    GenContext* gc = gen(L)->gc;
    if(gc->notes.count(key))
        return luaL_error(L, "jitkc.note: the artifact already has a note '%s'", key.c_str());
    std::string text;
    if(lua_type(L, 2) == LUA_TSTRING)
    {
        nlohmann::json j = nlohmann::json::parse(lua_tostring(L, 2), nullptr, false);
        if(j.is_discarded())
            return luaL_error(L, "jitkc.note '%s': the string is not valid JSON", key.c_str());
        text = j.dump();
    }
    else
        text = noteJson(L, 2, 0).dump();
    constexpr size_t kMaxNoteBytes = size_t(1) << 20;
    if(gc->noteBytes + text.size() + key.size() > kMaxNoteBytes)
        return luaL_error(L, "jitkc.note '%s': notes exceed 1 MiB per artifact", key.c_str());
    gc->noteBytes += text.size() + key.size();
    gc->notes[key] = std::move(text);
    return 0;
}

// Scheduling-group mask by name (llvm.amdgcn.sched.group.barrier / sched.barrier masks) or number.
int64_t schedMask(lua_State* L, int idx)
{
    if(lua_isinteger(L, idx))
        return intArg(L, idx, 0, 0x7ff, "schedule: mask");
    static const std::pair<const char*, int64_t> masks[] = {{"none", 0},
                                                            {"alu", 1},
                                                            {"valu", 2},
                                                            {"salu", 4},
                                                            {"mfma", 8},
                                                            {"wmma", 8},
                                                            {"vmem", 16},
                                                            {"vmem_read", 32},
                                                            {"vmem_write", 64},
                                                            {"ds", 128},
                                                            {"ds_read", 256},
                                                            {"ds_write", 512},
                                                            {"trans", 1024}};
    const char* n = luaL_checkstring(L, idx);
    for(const auto& [name, m] : masks)
        if(!std::strcmp(n, name))
            return m;
    luaL_error(L,
               "schedule: unknown group '%s' (alu valu salu mfma wmma vmem vmem_read vmem_write ds "
               "ds_read ds_write trans, or a mask)",
               n);
    return 0;
}

// jitkc.schedule(pattern, fn [, {reps = 1, sync = n, fence = false}]) -> fn's results. A schedule region:
// fn builds straight-line code (no device if / loop / ret inside: a schedule applies to one basic block),
// then the region's sched_group_barrier sequence follows it: `reps` times the groups of
// pattern = {{"mfma", 1}, {"ds_read", 2}, ...}, all with the region's own sync id (allocated per region
// from 1, or `sync`), so two regions never share one pipeline. fence = true puts sched.barrier(0) before
// the region and after the sequence: nothing from outside is scheduled into it. These are scheduler
// hints: the ISA order is LLVM's (judge by the ISA).
int b_schedule(lua_State* L)
{
    luaL_checktype(L, 1, LUA_TTABLE);
    luaL_checktype(L, 2, LUA_TFUNCTION);
    std::vector<std::pair<int64_t, int64_t>> groups;
    for(lua_Integer i = 1; i <= luaL_len(L, 1); ++i)
    {
        lua_geti(L, 1, i);
        if(!lua_istable(L, -1))
            return luaL_error(
                L, "jitkc.schedule: pattern entry #%d must be {group, count}", static_cast<int>(i));
        lua_geti(L, -1, 1);
        int64_t mask = schedMask(L, -1);
        lua_geti(L, -2, 2);
        int64_t n = intArg(L, -1, 1, 1024, "schedule: count");
        lua_pop(L, 3);
        groups.emplace_back(mask, n);
    }
    if(groups.empty())
        return luaL_error(L, "jitkc.schedule: empty pattern");
    int64_t reps = 1, sync = -1;
    bool fence = false;
    if(!lua_isnoneornil(L, 3))
    {
        luaL_checktype(L, 3, LUA_TTABLE);
        lua_pushnil(L);
        while(lua_next(L, 3))
        {
            const char* k = lua_type(L, -2) == LUA_TSTRING ? lua_tostring(L, -2) : "?";
            if(!std::strcmp(k, "reps"))
                reps = intArg(L, -1, 1, 4096, "schedule: reps");
            else if(!std::strcmp(k, "sync"))
                sync = intArg(L, -1, 0, 1 << 20, "schedule: sync");
            else if(!std::strcmp(k, "fence"))
                fence = lua_toboolean(L, -1);
            else
                return luaL_error(L, "jitkc.schedule: unknown option '%s' (reps, sync, fence)", k);
            lua_pop(L, 1);
        }
    }
    Builder& b = B(L);
    const Type i32 = Type::scalarTy(Scalar::I32);
    const size_t mark = b.regionMark();
    if(fence)
        b.intrinsic("llvm.amdgcn.sched.barrier", Type::voidTy(), {b.constInt(i32, 0)});
    lua_settop(L, 2);
    lua_call(L, 0, LUA_MULTRET);
    checkBuilder(L);
    if(!b.straightLineSince(mark))
        return luaL_error(
            L,
            "jitkc.schedule: the region contains a device if / loop / ret; a schedule region must "
            "be "
            "straight-line "
            "code (one basic block): put the jitkc.schedule call inside the loop body instead");
    if(sync < 0)
        sync = b.kernel().nextSyncId++;
    for(int64_t r = 0; r < reps; ++r)
        for(const auto& [mask, n] : groups)
            b.intrinsic("llvm.amdgcn.sched.group.barrier",
                        Type::voidTy(),
                        {b.constInt(i32, mask), b.constInt(i32, n), b.constInt(i32, sync)});
    if(fence)
        b.intrinsic("llvm.amdgcn.sched.barrier", Type::voidTy(), {b.constInt(i32, 0)});
    checkBuilder(L);
    return lua_gettop(L) - 1; // fn's results (index 1 is the pattern)
}

// jitkc.setprio(n): s_setprio n (0..3), the wave's issue priority (ping-pong: the wave group in its MMA
// stage raises it).
int b_setprio(lua_State* L)
{
    const int64_t n = intArg(L, 1, 0, 3, "setprio");
    B(L).intrinsic(
        "llvm.amdgcn.s.setprio", Type::voidTy(), {B(L).constInt(Type::scalarTy(Scalar::I16), n)});
    checkBuilder(L);
    return 0;
}

void registerAll(lua_State* L)
{
    luaL_newmetatable(L, kValueMT);
    const luaL_Reg meta[] = {{"__add", l_add},
                             {"__sub", l_sub},
                             {"__mul", l_mul},
                             {"__div", l_div},
                             {"__mod", l_mod},
                             {"__idiv", l_idiv},
                             {"__unm", l_unm},
                             {"__band", l_band},
                             {"__bor", l_bor},
                             {"__bxor", l_bxor},
                             {"__shl", l_shl},
                             {"__shr", l_shr},
                             {"__eq", l_eq_meta},
                             {"__lt", l_lt_meta},
                             {"__le", l_le_meta},
                             {"__index", l_value_index},
                             {"__newindex", l_value_newindex},
                             {"__tostring", l_value_tostring},
                             {nullptr, nullptr}};
    luaL_setfuncs(L, meta, 0);
    lua_newtable(L);
    const luaL_Reg methods[]
        = {{"type", m_type},   {"cast", m_cast},       {"ucast", m_ucast},   {"bitcast", m_bitcast},
           {"trunc", m_trunc}, {"at", m_at},           {"gep", m_gep},       {"load", m_load},
           {"store", m_store}, {"extract", m_extract}, {"insert", m_insert}, {"lt", l_lt},
           {"le", l_le},       {"gt", l_gt},           {"ge", l_ge},         {"eq", l_eq},
           {"ne", l_ne},       {"ult", l_ult},         {"ule", l_ule},       {"ugt", l_ugt},
           {"uge", l_uge},     {nullptr, nullptr}};
    luaL_setfuncs(L, methods, 0);
    lua_setfield(L, -2, "methods");
    lua_pop(L, 1);

    luaL_newmetatable(L, kAliasMT); // alias domain / scope handles (opaque)
    lua_pop(L, 1);

    luaL_newmetatable(L, kFuncMT); // jitkc.func handles: callable
    lua_pushcfunction(L, func_call);
    lua_setfield(L, -2, "__call");
    lua_pushcfunction(L, func_tostring);
    lua_setfield(L, -2, "__tostring");
    lua_pop(L, 1);

    luaL_newmetatable(L, kVarMT);
    lua_newtable(L);
    const luaL_Reg vm[] = {{"get", v_get}, {"set", v_set}, {nullptr, nullptr}};
    luaL_setfuncs(L, vm, 0);
    lua_setfield(L, -2, "__index");
    lua_pop(L, 1);

    lua_newtable(L);
    const luaL_Reg fns[] = {{"const", b_const},
                            {"thread_id", b_thread_id},
                            {"block_id", b_block_id},
                            {"block_size", b_block_size},
                            {"global_id", b_global_id},
                            {"sqrt", b_sqrt},
                            {"rsqrt", b_rsqrt},
                            {"exp", b_exp},
                            {"exp2", b_exp2},
                            {"log", b_log},
                            {"log2", b_log2},
                            {"abs", b_abs},
                            {"floor", b_floor},
                            {"ceil", b_ceil},
                            {"min", b_min},
                            {"max", b_max},
                            {"fma", b_fma},
                            {"select", b_select},
                            {"cast", b_cast},
                            {"bitcast", b_bitcast},
                            {"splat", b_splat},
                            {"vec", b_vec},
                            {"barrier", b_barrier},
                            {"ret", b_ret},
                            {"lds", b_lds},
                            {"atomic_add", b_atomic_add},
                            {"atomic", b_atomic},
                            {"atomic_cas", b_atomic_cas},
                            {"fence", b_fence},
                            {"repeat_until", b_repeat_until},
                            {"wait", b_wait},
                            {"asm", b_asm},
                            {"param_facts", b_param_facts},
                            {"umin", b_umin},
                            {"umax", b_umax},
                            {"shuffle", b_shuffle},
                            {"concat", b_concat},
                            {"fcmp", b_fcmp},
                            {"alias_domain", b_alias_domain},
                            {"alias_scope", b_alias_scope},
                            {"alias", b_alias},
                            {"intrinsic", b_intrinsic},
                            {"if_", b_if},
                            {"for_", b_for},
                            {"var", b_var},
                            {"require", b_require},
                            {"fn_attr", b_fn_attr},
                            {"buffer", b_buffer},
                            {"autovectorize", b_autovectorize},
                            {"block_order", b_block_order},
                            {"flat_workgroup_min", b_flat_workgroup_min},
                            {"ir_flags", b_ir_flags},
                            {"call", b_call_any},
                            {"opaque", b_opaque},
                            {"fast_math", b_fast_math},
                            {"symbol", b_symbol},
                            {"llvm_option", b_llvm_option},
                            {"prologue", hookCall},
                            {"epilogue", hookEpilogue},
                            {"and_", b_and},
                            {"or_", b_or},
                            {"not_", b_not},
                            {"lt", l_lt},
                            {"le", l_le},
                            {"gt", l_gt},
                            {"ge", l_ge},
                            {"eq", l_eq},
                            {"ne", l_ne},
                            {"ult", l_ult},
                            {"ule", l_ule},
                            {"ugt", l_ugt},
                            {"uge", l_uge},
                            {"udiv", b_udiv},
                            {"urem", b_urem},
                            {"ushr", b_ushr},
                            {"import", b_import},
                            {"llvm_version", b_llvm_version},
                            // device functions, features, hints, notes, hooks, schedule regions
                            {"func", b_func},
                            {"has", b_has},
                            {"uniform", b_uniform},
                            {"assume", b_assume},
                            {"num_groups", b_num_groups},
                            {"note", b_note},
                            {"hooks", b_hooks},
                            {"schedule", b_schedule},
                            {"setprio", b_setprio},
                            {nullptr, nullptr}};
    luaL_setfuncs(L, fns, 0);
    lua_setglobal(L, "jitkc");
}

void pushVal(lua_State* L, const desc::Val& v)
{
    if(auto* i = std::get_if<int64_t>(&v))
        lua_pushinteger(L, *i);
    else if(auto* b = std::get_if<bool>(&v))
        lua_pushboolean(L, *b);
    else
        lua_pushstring(L, std::get<std::string>(v).c_str());
}

// print(...) in kernel code: jitkc's stdout is JSON, so debug output goes to stderr, prefixed
// with the kernel line ("[vector_add.jitkc:12] ..."). Arguments are tab-separated like Lua's print.
int l_print(lua_State* L)
{
    std::string line = "[" + kernelLocation(L) + "]";
    int n = lua_gettop(L);
    for(int i = 1; i <= n; ++i)
    {
        line += i == 1 ? " " : "\t";
        line += luaL_tolstring(L, i, nullptr);
        lua_pop(L, 1);
    }
    std::fprintf(stderr, "%s\n", line.c_str());
    return 0;
}

// Compile-time budget for kernel code (RFC 0023 A3/A8: a bounded worst case, never a hang or
// an out-of-memory host). Counted, not timed, so whether a kernel fits is deterministic (A5).
constexpr size_t kLuaMemoryCap = size_t(256) << 20; // bytes the Lua state may hold
constexpr uint64_t kLuaStepCap
    = 50'000'000; // Lua VM instructions (the largest shipped kernel uses ~1M)
constexpr int kLuaHookEvery = 1000;

struct LuaBudget
{
    size_t used = 0;
    uint64_t steps = 0;
    bool memoryHit = false;
};

void* budgetAlloc(void* ud, void* ptr, size_t osize, size_t nsize)
{
    auto* b = static_cast<LuaBudget*>(ud);
    size_t old = ptr ? osize : 0; // for a new block osize is a type tag, not a size
    if(nsize == 0)
    {
        std::free(ptr);
        b->used -= old;
        return nullptr;
    }
    if(nsize > old && b->used - old + nsize > kLuaMemoryCap)
    {
        b->memoryHit = true;
        return nullptr; // Lua raises LUA_ERRMEM
    }
    void* p = std::realloc(ptr, nsize);
    if(p)
        b->used = b->used - old + nsize;
    return p;
}

void budgetHook(lua_State* L, lua_Debug*)
{
    void* ud = nullptr;
    lua_getallocf(L, &ud);
    auto* b = static_cast<LuaBudget*>(ud);
    b->steps += kLuaHookEvery;
    if(b->steps > kLuaStepCap)
        luaL_error(
            L,
            "compile-time budget exceeded: kernel code ran more than %d million Lua instructions "
            "(an endless or very long Lua loop? device loops are jitkc.for_)",
            static_cast<int>(kLuaStepCap / 1000000));
}

// Lua patterns backtrack exponentially and run inside one C call, out of the instruction hook's
// reach, so string.find/match/gmatch/gsub are not part of the kernel language.
int l_no_patterns(lua_State* L)
{
    return luaL_error(
        L, "string pattern functions (find, match, gmatch, gsub) are not available in kernel code");
}

int traceback(lua_State* L)
{
    const char* msg = lua_type(L, 1) == LUA_TSTRING || lua_type(L, 1) == LUA_TNUMBER
                          ? lua_tostring(L, 1)
                          : nullptr;
    std::string fallback
        = std::string("error object is a ") + luaL_typename(L, 1) + " value, not a message";
    luaL_traceback(L, L, msg ? msg : fallback.c_str(), 1);
    return 1;
}

} // namespace

Generator luaGenerator(const desc::KernelFile& kf, const std::string& chunkName)
{
    std::string code = kf.code;
    int firstLine = kf.codeFirstLine;
    return [code, firstLine, chunkName](GenContext& gc) -> std::string {
        LuaBudget budget;
        lua_State* L = lua_newstate(budgetAlloc, &budget);
        if(!L)
            return "lua: out of memory";
        lua_sethook(L, budgetHook, LUA_MASKCOUNT, kLuaHookEvery);
        // Sandbox: no io, os, package, debug; no file loading.
        luaL_requiref(L, LUA_GNAME, luaopen_base, 1);
        luaL_requiref(L, LUA_TABLIBNAME, luaopen_table, 1);
        luaL_requiref(L, LUA_STRLIBNAME, luaopen_string, 1);
        luaL_requiref(L, LUA_MATHLIBNAME, luaopen_math, 1);
        lua_pop(L, 4);
        for(const char* g : {"dofile", "loadfile", "load", "require", "collectgarbage"})
        {
            lua_pushnil(L);
            lua_setglobal(L, g);
        }
        lua_getglobal(L, "string");
        for(const char* f : {"find", "match", "gmatch", "gsub"})
        {
            lua_pushcfunction(L, l_no_patterns);
            lua_setfield(L, -2, f);
        }
        lua_pop(L, 1);
        lua_getglobal(L, "math");
        lua_pushnil(L);
        lua_setfield(L, -2, "random");
        lua_pushnil(L);
        lua_setfield(L, -2, "randomseed");
        lua_pop(L, 1);

        lua_pushcfunction(L, l_print);
        lua_setglobal(L, "print");

        LuaGen g{&gc, {}, chunkName, {}};
        lua_pushlightuserdata(L, &g);
        lua_setfield(L, LUA_REGISTRYINDEX, "jitkc.gen");
        registerAll(L);
        // Every op and value built from here on records the kernel line that built it.
        gc.b.setLocationProvider([L] { return kernelLocation(L); });

        // Params are globals; knobs and target facts are read-only tables.
        for(auto& [name, v] : gc.params)
        {
            pushValue(L, v);
            lua_setglobal(L, name.c_str());
        }
        lua_newtable(L);
        for(auto& [name, v] : gc.knobs)
        {
            pushVal(L, v);
            lua_setfield(L, -2, name.c_str());
        }
        lua_setglobal(L, "knob");
        lua_newtable(L);
        for(const char* f : {"name",
                             "wave_size",
                             "lds_bytes",
                             "is_rdna",
                             "is_cdna",
                             "has_wmma",
                             "has_mfma",
                             "gfx_major",
                             "buffer_rsrc_word3",
                             "wmma_layout"})
            if(auto v = desc::targetFact(gc.target, f))
            {
                pushVal(L, *v);
                lua_setfield(L, -2, f);
            }
        lua_setglobal(L, "target");

        // Imported modules: a cache by name, and the base environment modules see (a copy of the
        // globals so far, i.e. without params and knobs).
        lua_newtable(L);
        lua_setfield(L, LUA_REGISTRYINDEX, "jitkc.modules");
        lua_newtable(L);
        lua_pushglobaltable(L);
        lua_pushnil(L);
        while(lua_next(L, -2) != 0)
        {
            bool skip = lua_type(L, -2) == LUA_TSTRING
                        && (gc.params.count(lua_tostring(L, -2))
                            || std::string(lua_tostring(L, -2)) == "knob"
                            || std::string(lua_tostring(L, -2)) == "_G");
            if(skip)
                lua_pop(L, 1);
            else
            {
                lua_pushvalue(L, -2);
                lua_insert(L, -2);
                lua_settable(L, -5);
            }
        }
        lua_pop(L, 1);
        lua_setfield(L, LUA_REGISTRYINDEX, "jitkc.modbase");

        // Pad with newlines so Lua line numbers match the kernel file.
        std::string padded(static_cast<size_t>(std::max(0, firstLine - 1)), '\n');
        padded += code;
        std::string chunk = "@" + chunkName;
        std::string err;
        lua_pushcfunction(L, traceback);
        // The error object may be any Lua value (error({}), error(nil)) or, after a foreign C++
        // exception, whatever is on the stack: never assume a string.
        auto errText = [&] {
            if(budget.memoryHit)
                return "compile-time memory budget exceeded: kernel code allocated more than "
                       + std::to_string(kLuaMemoryCap >> 20) + " MB of Lua memory";
            const char* m = lua_type(L, -1) == LUA_TSTRING || lua_type(L, -1) == LUA_TNUMBER
                                ? lua_tostring(L, -1)
                                : nullptr;
            return std::string(m ? m : "error object is not a string");
        };
        if(luaL_loadbuffer(L, padded.data(), padded.size(), chunk.c_str()) != LUA_OK)
            err = "lua: " + errText();
        else if(lua_pcall(L, 0, 0, -2) != LUA_OK)
            err = "kernel code: " + errText();
        gc.b.setLocationProvider(nullptr);
        lua_close(L);
        return err;
    };
}

} // namespace jitkc

#else

namespace jitkc
{
bool haveLua()
{
    return false;
}
Generator luaGenerator(const desc::KernelFile&, const std::string&)
{
    return [](GenContext&) { return std::string("this jitkc build has no Lua front end"); };
}
} // namespace jitkc

#endif
