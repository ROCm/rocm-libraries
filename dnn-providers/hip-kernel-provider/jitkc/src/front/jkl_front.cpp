// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The front end: runs a kernel file's code section (jkl, kb/language/jkl.md) in a sandboxed interpreter state that
// sees the descriptor's params as globals, the knob values as `knob`, target facts as `target`, and the `jitkc`
// builder module. jkl control flow runs at compile time; device control flow is jitkc.if_ / jitkc.for_. The front
// end is internal to jitkc: kernels never see the embedding API.
#include "core/compiler.h"

// Kernel code runs on jkl (src/jkl, kb/language/jkl.md). Errors unwind as C++ exceptions, so the destructors of
// the C++ locals in the jitkc.* functions below run when a kernel error is raised.
#include "jkl/api.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace jitkc
{

namespace
{

using namespace jitkc::ir;

const char* kValueMT = "jitkc.Value";
const char* kVarMT = "jitkc.Var";

struct FrontGen
{
    GenContext* gc;
    std::string error; // first error raised through the builder
    std::string kernelChunk; // the kernel file's chunk name ("vadd.jitkc"), for location chains
    std::vector<std::string> importing; // modules being loaded, outermost first (cycle detection)
};

FrontGen* gen(jkl_State* l)
{
    jkl_getfield(l, JKL_REGISTRYINDEX, "jitkc.gen");
    auto* g = static_cast<FrontGen*>(jkl_touserdata(l, -1));
    jkl_pop(l, 1);
    return g;
}
Builder& currentBuilder(jkl_State* l)
{
    return gen(l)->gc->b;
}

// Raises a jkl error if the builder has failed, so the error points at the kernel line.
void checkBuilder(jkl_State* l)
{
    if(!currentBuilder(l).ok())
    {
        jklL_error(l, "%s", currentBuilder(l).error().c_str());
    }
}

void pushValue(jkl_State* l, Value* v)
{
    auto** ud = static_cast<Value**>(jkl_newuserdatauv(l, sizeof(Value*), 0));
    *ud = v;
    jklL_setmetatable(l, kValueMT);
}

Value* toValueOrNull(jkl_State* l, int idx)
{
    if(auto** ud = static_cast<Value**>(jklL_testudata(l, idx, kValueMT)))
    {
        return *ud;
    }
    return nullptr;
}

// The device value at idx, or a jkl error naming what was passed instead. Methods and
// metamethods can be reached with any receiver (`local f = v.type; f(5)`), so none may assume one.
Value* checkValue(jkl_State* l, int idx, const char* what)
{
    if(Value* v = toValueOrNull(l, idx))
    {
        return v;
    }
    jklL_error(l, "%s: expected a device value, got %s", what, jklL_typename(l, idx));
    return nullptr;
}

// Integer argument in [lo, hi] (optional when def is given); no silent truncation to int/uint32.
int64_t intArg(jkl_State* l,
               int idx,
               int64_t lo,
               int64_t hi,
               const char* what,
               std::optional<int64_t> def = std::nullopt)
{
    const int64_t v = def && jkl_isnoneornil(l, idx) ? *def : jklL_checkinteger(l, idx);
    if(v < lo || v > hi)
    {
        jklL_error(l,
                   "%s: %I is out of range [%I, %I]",
                   what,
                   static_cast<jkl_Integer>(v),
                   static_cast<jkl_Integer>(lo),
                   static_cast<jkl_Integer>(hi));
    }
    return v;
}

Type parseTypeArg(jkl_State* l, int idx)
{
    const char* s = jklL_checkstring(l, idx);
    auto t = parseType(s);
    if(!t)
    {
        jklL_error(
            l, "unknown type '%s' (use f16, bf16, f32, i32, vec<f16,8>, ptr<f32,global>, ...)", s);
    }
    return *t;
}

// Converts a jkl value to an IR value of type `like` (numbers become constants of that type).
Value* toValue(jkl_State* l, int idx, const Type* like)
{
    if(Value* v = toValueOrNull(l, idx))
    {
        return v;
    }
    if(jkl_isboolean(l, idx))
    {
        return currentBuilder(l).constInt(Type::scalarTy(Scalar::I1), jkl_toboolean(l, idx));
    }
    if(jkl_isnumber(l, idx) != 0)
    {
        Type t = Type::scalarTy(Scalar::F32);
        if(like != nullptr)
        {
            t = *like;
        }
        else if(jkl_isinteger(l, idx) != 0)
        {
            t = Type::scalarTy(Scalar::I32);
        }
        if(t.isPointer())
        {
            t = Type::scalarTy(Scalar::I32);
        }
        if(t.isFloatElem())
        {
            return currentBuilder(l).constFloat(t, jkl_tonumber(l, idx));
        }
        if(jkl_isinteger(l, idx) == 0)
        {
            jklL_error(l,
                       "number %f used where an integer of type %s is needed",
                       jkl_tonumber(l, idx),
                       t.str().c_str());
        }
        return currentBuilder(l).constInt(t, jkl_tointeger(l, idx));
    }
    jklL_error(l, "expected a device value or number, got %s", jklL_typename(l, idx));
    return nullptr;
}

// The source line being executed ("vector_add.jitkc:12"), or "" when no jkl frame is active.
// Stamped on every IR op and value, and used to prefix print(). When the innermost line is in an
// imported module, the kernel line that (indirectly) called it comes first:
// "vadd.jitkc:93 via std/wmma.lua:40".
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
        if(ar.currentline <= 0 || (ar.source == nullptr) || ar.source[0] != '@')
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

// The type a number operand of a binary op is promoted to: the first device operand's type.
const Type* promotionType(const Value* a, const Value* b)
{
    if(a != nullptr)
    {
        return &a->type;
    }
    if(b != nullptr)
    {
        return &b->type;
    }
    return nullptr;
}

// Binary op with number promotion against the other operand's type.
int binop(jkl_State* l, OpKind k, bool isUnsigned = false)
{
    Value* a = toValueOrNull(l, 1);
    Value* b = toValueOrNull(l, 2);
    const Type* like = promotionType(a, b);
    Value* x = toValue(l, 1, like);
    Value* y = toValue(l, 2, like);
    Value* r = currentBuilder(l).binary(k, x, y, isUnsigned);
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}

int lAdd(jkl_State* l)
{
    return binop(l, OpKind::ADD);
}
int lSub(jkl_State* l)
{
    return binop(l, OpKind::SUB);
}
int lMul(jkl_State* l)
{
    return binop(l, OpKind::MUL);
}
int lDiv(jkl_State* l)
{
    return binop(l, OpKind::DIV);
}
int lMod(jkl_State* l)
{
    return binop(l, OpKind::REM);
}
// a // b on integer device values is IR div: it truncates toward zero like C (-7 // 2 == -3 on
// the device), unlike jkl's floor division of numbers. On floats it is an error, since jkl's
// `//` promises a floor that `/` does not give.
int lIdiv(jkl_State* l)
{
    Value* a = toValueOrNull(l, 1);
    Value* b = toValueOrNull(l, 2);
    if((a == nullptr) && (b == nullptr))
    {
        return jklL_error(l,
                          "'//': expected a device value, got %s and %s",
                          jklL_typename(l, 1),
                          jklL_typename(l, 2));
    }
    const Type& t = (a != nullptr) ? a->type : b->type;
    if(t.isFloatElem())
    {
        return jklL_error(
            l,
            "'//' on a %s device value: use '/' (and jitkc.floor if you need a floor)",
            t.str().c_str());
    }
    return binop(l, OpKind::DIV);
}
// Unsigned integer forms: jitkc.udiv(a, b), jitkc.urem(a, b), jitkc.ushr(a, b) (logical shift).
int bUdiv(jkl_State* l)
{
    return binop(l, OpKind::DIV, true);
}
int bUrem(jkl_State* l)
{
    return binop(l, OpKind::REM, true);
}
int bUshr(jkl_State* l)
{
    return binop(l, OpKind::SHR, true);
}
int lBand(jkl_State* l)
{
    return binop(l, OpKind::AND);
}
int lBor(jkl_State* l)
{
    return binop(l, OpKind::OR);
}
int lBxor(jkl_State* l)
{
    return binop(l, OpKind::XOR);
}
int lShl(jkl_State* l)
{
    return binop(l, OpKind::SHL);
}
int lShr(jkl_State* l)
{
    return binop(l, OpKind::SHR);
}
int lUnm(jkl_State* l)
{
    Value* r = currentBuilder(l).unary(OpKind::NEG, toValue(l, 1, nullptr));
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}

int cmpop(jkl_State* l, CmpPred p, bool isUnsigned = false)
{
    Value* a = toValueOrNull(l, 1);
    Value* b = toValueOrNull(l, 2);
    const Type* like = promotionType(a, b);
    Value* r = currentBuilder(l).cmp(p, toValue(l, 1, like), toValue(l, 2, like), isUnsigned);
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}
int lLt(jkl_State* l)
{
    return cmpop(l, CmpPred::LT);
}
int lLe(jkl_State* l)
{
    return cmpop(l, CmpPred::LE);
}
int lGt(jkl_State* l)
{
    return cmpop(l, CmpPred::GT);
}
int lGe(jkl_State* l)
{
    return cmpop(l, CmpPred::GE);
}
int lEq(jkl_State* l)
{
    return cmpop(l, CmpPred::EQ);
}
int lNe(jkl_State* l)
{
    return cmpop(l, CmpPred::NE);
}
int lUlt(jkl_State* l)
{
    return cmpop(l, CmpPred::LT, true);
}
int lUle(jkl_State* l)
{
    return cmpop(l, CmpPred::LE, true);
}
int lUgt(jkl_State* l)
{
    return cmpop(l, CmpPred::GT, true);
}
int lUge(jkl_State* l)
{
    return cmpop(l, CmpPred::GE, true);
}

// jkl's relational operators must return a jkl boolean, so they cannot build a device compare.
// Without these, `a == b` silently compares object identity; `a < b` gave a cryptic error.
// Note jkl only consults __eq when both sides are device values: `v == 3` is always false and
// `v == v` always true without reaching here.
int lEqMeta(jkl_State* l)
{
    return jklL_error(l,
                      "'==' / '~=' on device values compares object identity: use a:eq(b) / "
                      "a:ne(b) (or jitkc.eq / jitkc.ne) for device comparisons");
}
int lLtMeta(jkl_State* l)
{
    return jklL_error(
        l,
        "'<' / '>' on device values: use a:lt(b) / a:gt(b) (or jitkc.lt / jitkc.gt) for "
        "device comparisons");
}
int lLeMeta(jkl_State* l)
{
    return jklL_error(
        l,
        "'<=' / '>=' on device values: use a:le(b) / a:ge(b) (or jitkc.le / jitkc.ge) "
        "for device comparisons");
}

// ptr[i] -> load; ptr[i] = v -> store. String keys are methods.
int lValueIndex(jkl_State* l)
{
    if(jkl_type(l, 2) == JKL_TSTRING)
    {
        jklL_getmetatable(l, kValueMT);
        jkl_getfield(l, -1, "methods");
        jkl_getfield(l, -1, jkl_tostring(l, 2));
        if(jkl_isnil(l, -1))
        {
            return jklL_error(l, "device value has no method '%s'", jkl_tostring(l, 2));
        }
        return 1;
    }
    Value* p = checkValue(l, 1, "indexing");
    if(!p->type.isPointer())
    {
        return jklL_error(l, "indexing a non-pointer value of type %s", p->type.str().c_str());
    }
    Value* at = currentBuilder(l).ptrAdd(p, toValue(l, 2, nullptr));
    const Type et = p->type.elementType();
    Value* r = currentBuilder(l).load(at, et);
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}

int lValueNewindex(jkl_State* l)
{
    Value* p = checkValue(l, 1, "store");
    if(!p->type.isPointer())
    {
        return jklL_error(
            l, "storing through a non-pointer value of type %s", p->type.str().c_str());
    }
    const Type et = p->type.elementType();
    Value* at = currentBuilder(l).ptrAdd(p, toValue(l, 2, nullptr));
    Value* v = toValue(l, 3, &et);
    if(v->type != et && v->type.isScalar())
    {
        v = currentBuilder(l).cast(v, et);
    }
    currentBuilder(l).store(at, v);
    checkBuilder(l);
    return 0;
}

int lValueTostring(jkl_State* l)
{
    Value* v = checkValue(l, 1, "tostring");
    jkl_pushfstring(l, "<%%%d : %s>", static_cast<int>(v->id), v->type.str().c_str());
    return 1;
}

// ---- methods

int mType(jkl_State* l)
{
    jkl_pushstring(l, checkValue(l, 1, "type")->type.str().c_str());
    return 1;
}
int mCast(jkl_State* l)
{
    Value* r = currentBuilder(l).cast(toValue(l, 1, nullptr), parseTypeArg(l, 2));
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}
int mUcast(jkl_State* l)
{
    Value* r = currentBuilder(l).ucast(toValue(l, 1, nullptr), parseTypeArg(l, 2));
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}
int mBitcast(jkl_State* l)
{
    Value* r = currentBuilder(l).bitcast(toValue(l, 1, nullptr), parseTypeArg(l, 2));
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}
int mAt(jkl_State* l)
{
    Value* r = currentBuilder(l).ptrAdd(toValue(l, 1, nullptr), toValue(l, 2, nullptr));
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}
// p:gep(T, i1, i2, ...): LLVM's multi-index getelementptr over the aggregate type T ("[64 x [72 x f16]]",
// "vec<f32,4>", "f16"); numbers become i32 indices. Wrap in jitkc.ir_flags("inbounds"[,"nuw"]) for the
// GEP's no-wrap flags. Returns a pointer to T's innermost scalar.
int mGep(jkl_State* l)
{
    Value* p = checkValue(l, 1, "gep");
    const char* t = jklL_checkstring(l, 2);
    const int n = jkl_gettop(l);
    if(n < 3)
    {
        return jklL_error(l, "gep: needs at least one index");
    }
    const Type i32 = Type::scalarTy(Scalar::I32);
    std::vector<Value*> idx;
    for(int i = 3; i <= n; ++i)
    {
        idx.push_back(toValue(l, i, &i32));
    }
    Value* r = currentBuilder(l).gep(p, t, idx);
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}
// ---- memory model: ordered atomics, fences, atomic loads/stores, spin loops, waits

Ordering parseOrder(jkl_State* l, const std::string& o, const char* what)
{
    if(o == "relaxed" || o == "monotonic")
    {
        return Ordering::MONOTONIC;
    }
    if(o == "acquire")
    {
        return Ordering::ACQUIRE;
    }
    if(o == "release")
    {
        return Ordering::RELEASE;
    }
    if(o == "acq_rel")
    {
        return Ordering::ACQ_REL;
    }
    if(o == "seq_cst")
    {
        return Ordering::SEQ_CST;
    }
    jklL_error(
        l, "%s: unknown order '%s' (relaxed, acquire, release, acq_rel, seq_cst)", what, o.c_str());
    return Ordering::MONOTONIC;
}

SyncScope parseScope(jkl_State* l, const std::string& sc, const char* what)
{
    if(sc == "system")
    {
        return SyncScope::SYSTEM;
    }
    if(sc == "agent")
    {
        return SyncScope::AGENT;
    }
    if(sc == "workgroup")
    {
        return SyncScope::WORKGROUP;
    }
    if(sc == "wave" || sc == "wavefront")
    {
        return SyncScope::WAVEFRONT;
    }
    if(sc == "cluster")
    {
        return SyncScope::CLUSTER;
    }
    jklL_error(l,
               "%s: unknown scope '%s' (wave, workgroup, agent, system; cluster on gfx1250)",
               what,
               sc.c_str());
    return SyncScope::AGENT;
}

uint16_t parseMd(jkl_State* l, int idx, const char* what)
{
    std::vector<std::string> names;
    if(jkl_type(l, idx) == JKL_TSTRING)
    {
        const std::string spec = jkl_tostring(l, idx);
        size_t pos = 0;
        while(pos <= spec.size())
        {
            const size_t c = spec.find(',', pos);
            const std::string t
                = spec.substr(pos, c == std::string::npos ? std::string::npos : c - pos);
            if(!t.empty())
            {
                names.push_back(t);
            }
            if(c == std::string::npos)
            {
                break;
            }
            pos = c + 1;
        }
    }
    else if(jkl_istable(l, idx))
    {
        idx = jkl_absindex(l, idx);
        for(jkl_Integer i = 1; i <= jklL_len(l, idx); ++i)
        {
            jkl_geti(l, idx, i);
            if(jkl_type(l, -1) != JKL_TSTRING)
            {
                jklL_error(l, "%s: md entries are strings", what);
            }
            names.emplace_back(jkl_tostring(l, -1));
            jkl_pop(l, 1);
        }
    }
    else if(!jkl_isnoneornil(l, idx))
    {
        jklL_error(l, "%s: md must be a string or a list of strings", what);
    }
    uint16_t md = 0;
    for(const std::string& n : names)
    {
        if(n == "no_fine_grained")
        {
            md |= MD_NO_FINE_GRAINED;
        }
        else if(n == "no_remote")
        {
            md |= MD_NO_REMOTE;
        }
        else if(n == "ignore_denormal")
        {
            md |= MD_IGNORE_DENORMAL;
        }
        else if(n == "invariant_load")
        {
            md |= MD_INVARIANT_LOAD;
        }
        else if(n == "last_use")
        {
            md |= MD_LAST_USE;
        }
        else if(n == "nontemporal")
        {
            md |= MD_NONTEMPORAL;
        }
        else
        {
            jklL_error(l,
                       "%s: unknown md '%s' (no_fine_grained, no_remote, ignore_denormal, "
                       "invariant_load, last_use, nontemporal)",
                       what,
                       n.c_str());
        }
    }
    return md;
}

// Reads an options table {order =, scope =, md =, fail_order =, weak =, align =}. A key outside
// `allowed` is an error (a misspelled key must not silently mean the default).
MemAttrs memOpts(jkl_State* l,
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
    if(jkl_isnoneornil(l, idx))
    {
        return m;
    }
    jklL_checktype(l, idx, JKL_TTABLE);
    idx = jkl_absindex(l, idx);
    jkl_pushnil(l);
    while(jkl_next(l, idx) != 0)
    {
        if(jkl_type(l, -2) != JKL_TSTRING
           || (std::strstr(allowed, (std::string(" ") + jkl_tostring(l, -2) + " ").c_str())
               == nullptr))
        {
            jklL_error(l,
                       "%s: unknown option '%s' (allowed:%s)",
                       what,
                       jkl_type(l, -2) == JKL_TSTRING ? jkl_tostring(l, -2) : "?",
                       allowed);
        }
        jkl_pop(l, 1);
    }
    const auto str = [&](const char* key, std::string& out) {
        jkl_getfield(l, idx, key);
        const bool has = !jkl_isnil(l, -1);
        if(has)
        {
            out = jklL_checkstring(l, -1);
        }
        jkl_pop(l, 1);
        return has;
    };
    std::string v;
    if(str("order", v))
    {
        m.ordering = parseOrder(l, v, what);
    }
    if(str("scope", v))
    {
        m.scope = parseScope(l, v, what);
    }
    if(str("fail_order", v))
    {
        m.failOrdering = parseOrder(l, v, what);
    }
    jkl_getfield(l, idx, "md");
    m.md = parseMd(l, -1, what);
    jkl_pop(l, 1);
    jkl_getfield(l, idx, "weak");
    m.weak = (jkl_toboolean(l, -1) != 0);
    jkl_pop(l, 1);
    if(align != nullptr)
    {
        jkl_getfield(l, idx, "align");
        if(!jkl_isnil(l, -1))
        {
            *align = static_cast<uint32_t>(intArg(l, -1, 0, MAX_ALIGN, "alignment", 0));
        }
        jkl_pop(l, 1);
    }
    return m;
}

// jitkc.atomic(op, p, v [, {order = "relaxed", scope = "agent", md = {...}}]) -> the old value.
// op: add, sub, and, or, xor, xchg, max, min, umax, umin; on float values add / sub / max / min are the
// float operations (also spelled fadd, fsub, fmax, fmin). Packed f16 / bf16 pairs: add, max, min.
int bAtomic(jkl_State* l)
{
    const std::string o = jklL_checkstring(l, 1);
    Value* p = toValue(l, 2, nullptr);
    const Type et = p->type.isPointer() ? p->type.elementType() : Type::scalarTy(Scalar::I32);
    Value* v = toValue(l, 3, &et);
    const bool fl = v->type.isFloatElem();
    static constexpr auto NAMES = std::to_array<std::pair<const char*, RmwOp>>({
        {"add", RmwOp::ADD},
        {"sub", RmwOp::SUB},
        {"and", RmwOp::AND},
        {"or", RmwOp::OR},
        {"xor", RmwOp::XOR},
        {"xchg", RmwOp::XCHG},
        {"max", RmwOp::MAX},
        {"min", RmwOp::MIN},
        {"umax", RmwOp::U_MAX},
        {"umin", RmwOp::U_MIN},
        {"fadd", RmwOp::F_ADD},
        {"fsub", RmwOp::F_SUB},
        {"fmax", RmwOp::F_MAX},
        {"fmin", RmwOp::F_MIN},
    });
    const auto found = std::ranges::find_if(NAMES, [&](const auto& n) { return o == n.first; });
    if(found == NAMES.end())
    {
        return jklL_error(l,
                          "jitkc.atomic: unknown op '%s' (add, sub, and, or, xor, xchg, max, min, "
                          "umax, umin; fadd, fsub, fmax, fmin)",
                          o.c_str());
    }
    RmwOp op = found->second;
    if(fl)
    {
        if(op == RmwOp::ADD)
        {
            op = RmwOp::F_ADD;
        }
        else if(op == RmwOp::SUB)
        {
            op = RmwOp::F_SUB;
        }
        else if(op == RmwOp::MAX)
        {
            op = RmwOp::F_MAX;
        }
        else if(op == RmwOp::MIN)
        {
            op = RmwOp::F_MIN;
        }
    }
    const MemAttrs m
        = memOpts(l, 4, "jitkc.atomic", Ordering::MONOTONIC, SyncScope::AGENT, " order scope md ");
    Value* r = currentBuilder(l).atomicRmw(op, p, v, m);
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}

// jitkc.atomic_cas(p, expected, desired [, {order = "relaxed", fail_order, scope = "agent", weak, md}])
//   -> old value, success (i1). fail_order defaults to the strongest a failure may have under order.
int bAtomicCas(jkl_State* l)
{
    Value* p = toValue(l, 1, nullptr);
    const Type et = p->type.isPointer() ? p->type.elementType() : Type::scalarTy(Scalar::I32);
    Value* e = toValue(l, 2, &et);
    Value* d = toValue(l, 3, &et);
    MemAttrs m = memOpts(l,
                         4,
                         "jitkc.atomic_cas",
                         Ordering::MONOTONIC,
                         SyncScope::AGENT,
                         " order fail_order scope weak md ");
    if(m.failOrdering == Ordering::NOT_ATOMIC)
    {
        if(m.ordering == Ordering::ACQ_REL || m.ordering == Ordering::ACQUIRE)
        {
            m.failOrdering = Ordering::ACQUIRE;
        }
        else if(m.ordering == Ordering::SEQ_CST)
        {
            m.failOrdering = Ordering::SEQ_CST;
        }
        else
        {
            m.failOrdering = Ordering::MONOTONIC;
        }
    }
    std::vector<Value*> r = currentBuilder(l).atomicCas(p, e, d, m);
    checkBuilder(l);
    pushValue(l, r[0]);
    pushValue(l, r[1]);
    return 2;
}

// jitkc.fence([order = "acq_rel" [, scope = "agent"]])
int bFence(jkl_State* l)
{
    const Ordering o = parseOrder(l, jklL_optstring(l, 1, "acq_rel"), "jitkc.fence");
    const SyncScope sc = parseScope(l, jklL_optstring(l, 2, "agent"), "jitkc.fence");
    currentBuilder(l).fence(o, sc);
    checkBuilder(l);
    return 0;
}

// jitkc.repeat_until(function() ... return done end): a do-while loop. The body runs, then the loop is
// left when `done` (i1) is true, else the body runs again (`br i1 done, exit, body`). Spin waits on a
// flag another workgroup writes: an acquire load inside, e.g. flag:load(0, "i32", {order = "acquire"}).
int bRepeatUntil(jkl_State* l)
{
    jklL_checktype(l, 1, JKL_TFUNCTION);
    currentBuilder(l).beginRepeat();
    checkBuilder(l);
    const int top = jkl_gettop(l);
    jkl_pushvalue(l, 1);
    jkl_call(l, 0, JKL_MULTRET);
    if(jkl_gettop(l) != top + 1)
    {
        return jklL_error(l,
                          "jitkc.repeat_until: the body must return exactly one value, the exit "
                          "condition (got %d)",
                          jkl_gettop(l) - top);
    }
    Value* done = jkl_isboolean(l, -1)
                      ? currentBuilder(l).constInt(Type::scalarTy(Scalar::I1), jkl_toboolean(l, -1))
                      : toValueOrNull(l, -1);
    if(done == nullptr)
    {
        return jklL_error(
            l, "jitkc.repeat_until: the body returned a %s, not a device i1", jklL_typename(l, -1));
    }
    jkl_settop(l, top);
    currentBuilder(l).endRepeat(done);
    checkBuilder(l);
    return 0;
}

// Counter waits in the target generation's form. s_waitcnt layouts: gfx9 vm[3:0,15:14] exp[6:4]
// lgkm[11:8]; gfx10 the same with lgkm[13:8]; gfx11 exp[2:0] lgkm[9:4] vm[15:10]; gfx12 and gfx1250 have
// split counters (s_wait_loadcnt / storecnt / dscnt / kmcnt / expcnt; gfx1250 has no expcnt). n < 0 = do not
// wait on it.
// vs (vector stores): s_waitcnt_vscnt on gfx10/11, folded into vm on gfx9, storecnt on gfx12.
void emitWait(jkl_State* l, int64_t vm, int64_t lgkm, int64_t exp, int64_t vs)
{
    Builder& b = currentBuilder(l);
    const std::string& target = gen(l)->gc->target;
    const desc::TargetInfo* t = desc::findTarget(target);
    if(t == nullptr)
    {
        jklL_error(l, "jitkc.wait: %s", desc::unknownTargetError(target).c_str());
    }
    const int g = static_cast<int>(t->gfxMajor);
    const auto need = [&](const char* what, int64_t n, int64_t max) {
        if(n > max)
        {
            jklL_error(l,
                       "jitkc.wait: %s = %d is more than the %s counter holds on %s (%d)",
                       what,
                       static_cast<int>(n),
                       what,
                       target.c_str(),
                       static_cast<int>(max));
        }
    };
    const Type i16 = Type::scalarTy(Scalar::I16);
    const Type i32 = Type::scalarTy(Scalar::I32);
    if(g >= 12)
    {
        need("vm", vm, 63);
        need("lgkm", lgkm, 63);
        need("exp", exp, 7);
        need("vs", vs, 63);
        const auto w = [&](const char* name, int64_t n) {
            if(n >= 0)
            {
                b.intrinsic(std::string("llvm.amdgcn.s.wait.") + name,
                            Type::voidTy(),
                            {b.constInt(i16, n)});
            }
        };
        w("loadcnt", vm);
        w("storecnt", vs);
        w("dscnt", lgkm);
        // KMCNT is 5 bits (S_WAIT_KMCNT reads SIMM16[4:0], RDNA4 ISA sec. 16.5): a larger count would be cut to its
        // low bits (40 waits for 8). The counter never exceeds 31, so a wait for at most 32..63 is a wait for 31.
        w("kmcnt", lgkm < 0 ? lgkm : std::min<int64_t>(lgkm, 31));
        // gfx1250 has no export counter (s_wait_expcnt does not exist there; a compute kernel exports nothing),
        // so an exp wait is satisfied as is.
        if(std::string(t->wmmaLayout) != "gfx1250")
        {
            w("expcnt", exp);
        }
        return;
    }
    if(g == 9 && vs >= 0)
    {
        vm = vm < 0 ? vs : std::min(vm, vs); // gfx9: stores count in vmcnt
    }
    need("vm", vm, 63);
    need("exp", exp, 7);
    const int64_t lgkmMax = g == 9 ? 15 : 63;
    need("lgkm", lgkm, lgkmMax);
    if(vm >= 0 || lgkm >= 0 || exp >= 0)
    {
        const int64_t v = vm < 0 ? 63 : vm;
        const int64_t e = exp < 0 ? 7 : exp;
        const int64_t lg = lgkm < 0 ? lgkmMax : lgkm;
        const int64_t imm = g == 11 ? (e | (lg << 4) | (v << 10))
                                    : ((v & 15) | ((v >> 4) << 14) | (e << 4) | (lg << 8));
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
// them host-side checks only. The host must check them before a launch (jitkcArtifactCheckArgs).
int bParamFacts(jkl_State* l)
{
    const std::string m = jklL_checkstring(l, 1);
    if(m != "assume" && m != "off")
    {
        return jklL_error(
            l, R"(jitkc.param_facts: mode must be "assume" or "off", got "%s")", m.c_str());
    }
    currentBuilder(l).kernel().assumeParamFacts = m == "assume";
    return 0;
}

int bWait(jkl_State* l)
{
    jklL_checktype(l, 1, JKL_TTABLE);
    std::array<int64_t, 4> c = {-1, -1, -1, -1};
    static constexpr auto KEYS = std::to_array<const char*>({"vm", "lgkm", "exp", "vs"});
    jkl_pushnil(l);
    while(jkl_next(l, 1) != 0)
    {
        size_t k = KEYS.size();
        if(jkl_type(l, -2) == JKL_TSTRING)
        {
            for(size_t i = 0; i < KEYS.size(); ++i)
            {
                if(std::strcmp(jkl_tostring(l, -2), KEYS[i]) == 0)
                {
                    k = i;
                }
            }
        }
        if(k == KEYS.size())
        {
            return jklL_error(l, "jitkc.wait: keys are vm, lgkm, exp, vs");
        }
        c[k] = intArg(l, -1, 0, 1 << 16, KEYS[k]);
        jkl_pop(l, 1);
    }
    emitWait(l, c[0], c[1], c[2], c[3]);
    checkBuilder(l);
    return 0;
}

// ---- inline asm, shuffles, unordered compares, alias scopes

// jitkc.asm(text, constraints, T, args... [, {side_effects = true}]): inline assembly (LLVM inline asm,
// AT&T dialect). T is "void" or the result type; constraints as LLVM's ("=v,v", "~{memory}"). The
// assembler checks the text for the target; an instruction the target lacks is a diagnostic.
// jitkc.asm(text, constraints, {T1, T2, ...}, args...): one result per output constraint ("=a,=a,0,1,v,v"),
// returned as jkl multiple results in output order (an LLVM struct return).
int bAsm(jkl_State* l)
{
    const std::string text = jklL_checkstring(l, 1);
    const std::string cons = jklL_checkstring(l, 2);
    std::vector<Type> rts;
    const bool multi = jkl_istable(l, 3);
    if(multi)
    {
        const jkl_Integer n = jklL_len(l, 3);
        if(n < 1 || std::cmp_greater(n, MAX_ASM_RESULTS))
        {
            return jklL_error(l,
                              "jitkc.asm: the result type table holds 1..%d types, got %d",
                              static_cast<int>(MAX_ASM_RESULTS),
                              static_cast<int>(n));
        }
        for(jkl_Integer i = 1; i <= n; ++i)
        {
            jkl_geti(l, 3, i);
            const char* ts = jkl_tostring(l, -1);
            auto t = (ts != nullptr) ? parseType(ts) : std::nullopt;
            if(!t || t->isVoid())
            {
                return jklL_error(l,
                                  "jitkc.asm: result type #%d must be a value type (\"f32\", "
                                  "\"vec<f32,4>\", ...), got %s",
                                  static_cast<int>(i),
                                  (ts != nullptr) ? ts : jklL_typename(l, -1));
            }
            rts.push_back(*t);
            jkl_pop(l, 1);
        }
    }
    const Type rt = multi ? Type::voidTy() : parseTypeArg(l, 3);
    int top = jkl_gettop(l);
    bool se = true;
    if(top >= 4 && jkl_istable(l, top))
    {
        jkl_pushnil(l);
        while(jkl_next(l, top) != 0)
        {
            if(jkl_type(l, -2) != JKL_TSTRING
               || (std::strcmp(jkl_tostring(l, -2), "side_effects") != 0))
            {
                return jklL_error(l, "jitkc.asm: the only option is side_effects");
            }
            se = (jkl_toboolean(l, -1) != 0);
            jkl_pop(l, 1);
        }
        --top;
    }
    std::vector<Value*> args;
    for(int i = 4; i <= top; ++i)
    {
        args.push_back(toValue(l, i, nullptr));
    }
    if(multi)
    {
        const std::vector<Value*> rs = currentBuilder(l).inlineAsm(text, cons, rts, args, se);
        checkBuilder(l);
        jklL_checkstack(l, static_cast<int>(rs.size()), "jitkc.asm: too many results");
        for(Value* r : rs)
        {
            pushValue(l, r);
        }
        return static_cast<int>(rs.size());
    }
    Value* r = currentBuilder(l).inlineAsm(text, cons, rt, args, se);
    checkBuilder(l);
    if(rt.isVoid())
    {
        return 0;
    }
    pushValue(l, r);
    return 1;
}

// jitkc.shuffle(a, b, {lanes...}): LLVM shufflevector; lane k < n takes a[k], n <= k < 2n takes b[k-n],
// -1 is a poison lane. The result has one lane per mask entry.
int bShuffle(jkl_State* l)
{
    Value* a = toValue(l, 1, nullptr);
    Value* b = toValue(l, 2, &a->type);
    jklL_checktype(l, 3, JKL_TTABLE);
    std::vector<int> mask;
    for(jkl_Integer i = 1; i <= jklL_len(l, 3); ++i)
    {
        jkl_geti(l, 3, i);
        mask.push_back(static_cast<int>(
            intArg(l, -1, -1, 2 * static_cast<int64_t>(MAX_LANES), "shuffle: mask lane")));
        jkl_pop(l, 1);
    }
    Value* r = currentBuilder(l).shuffle(a, b, mask);
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}

// jitkc.concat(a, b): the lanes of a then b (one shufflevector).
int bConcat(jkl_State* l)
{
    Value* a = toValue(l, 1, nullptr);
    Value* b = toValue(l, 2, &a->type);
    std::vector<int> mask;
    for(int i = 0; a->type.isVector() && std::cmp_less(i, 2 * a->type.lanes); ++i)
    {
        mask.push_back(i);
    }
    Value* r = currentBuilder(l).shuffle(a, b, mask);
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}

// jitkc.fcmp(pred, a, b): any LLVM float predicate: oeq one olt ole ogt oge ord uno ueq une ult ule ugt uge.
int bFcmp(jkl_State* l)
{
    const std::string p = jklL_checkstring(l, 1);
    static constexpr auto PREDS = std::to_array<std::pair<const char*, CmpPred>>({
        {"oeq", CmpPred::EQ},
        {"une", CmpPred::NE},
        {"olt", CmpPred::LT},
        {"ole", CmpPred::LE},
        {"ogt", CmpPred::GT},
        {"oge", CmpPred::GE},
        {"ord", CmpPred::ORD},
        {"uno", CmpPred::UNO},
        {"one", CmpPred::ONE},
        {"ueq", CmpPred::UEQ},
        {"ult", CmpPred::U_LT},
        {"ule", CmpPred::U_LE},
        {"ugt", CmpPred::U_GT},
        {"uge", CmpPred::U_GE},
    });
    for(const auto& [n, cp] : PREDS)
    {
        if(p == n)
        {
            Value* a = toValueOrNull(l, 2);
            Value* b = toValueOrNull(l, 3);
            const Type* like = promotionType(a, b);
            Value* r = currentBuilder(l).cmp(cp, toValue(l, 2, like), toValue(l, 3, like));
            checkBuilder(l);
            pushValue(l, r);
            return 1;
        }
    }
    return jklL_error(l,
                      "jitkc.fcmp: unknown predicate '%s' (oeq one olt ole ogt oge ord uno ueq une "
                      "ult ule ugt uge)",
                      p.c_str());
}

// v:trunc(T): integer truncation keeping the low bits (to i1: the lowest bit; v:cast("i1") is v != 0).
int mTrunc(jkl_State* l)
{
    Value* r = currentBuilder(l).trunc(toValue(l, 1, nullptr), parseTypeArg(l, 2));
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}

// Alias scopes (LLVM scoped-noalias metadata). jitkc.alias_domain([name]) -> domain;
// jitkc.alias_scope(domain [, name]) -> scope; jitkc.alias({scope = {s...}, noalias = {s...}}, fn) runs fn
// with !alias.scope / !noalias on every load, store, atomic and intrinsic call it builds. A handle is
// the jkl integer the kernel table indexes, wrapped in a table {jitkc_alias = kind, id = n}.
const char* kAliasMT = "jitkc.Alias";
struct AliasHandle
{
    bool domain;
    uint32_t id;
};
int pushAlias(jkl_State* l, bool domain, uint32_t id)
{
    auto* h = static_cast<AliasHandle*>(jkl_newuserdatauv(l, sizeof(AliasHandle), 0));
    *h = {.domain = domain, .id = id};
    jklL_setmetatable(l, kAliasMT);
    return 1;
}
AliasHandle* checkAlias(jkl_State* l, int idx, bool domain, const char* what)
{
    auto* h = static_cast<AliasHandle*>(jklL_testudata(l, idx, kAliasMT));
    if((h == nullptr) || h->domain != domain)
    {
        jklL_error(l,
                   "%s: expected an alias %s (from jitkc.alias_%s)",
                   what,
                   domain ? "domain" : "scope",
                   domain ? "domain" : "scope");
    }
    return h;
}
int bAliasDomain(jkl_State* l)
{
    Kernel& k = currentBuilder(l).kernel();
    if(k.aliasDomains.size() >= 4096)
    {
        return jklL_error(l, "jitkc.alias_domain: at most 4096 domains");
    }
    k.aliasDomains.emplace_back(jklL_optstring(l, 1, ""));
    return pushAlias(l, true, static_cast<uint32_t>(k.aliasDomains.size() - 1));
}
int bAliasScope(jkl_State* l)
{
    AliasHandle* d = checkAlias(l, 1, true, "jitkc.alias_scope");
    Kernel& k = currentBuilder(l).kernel();
    if(k.aliasScopes.size() >= 65536)
    {
        return jklL_error(l, "jitkc.alias_scope: at most 65536 scopes");
    }
    k.aliasScopes.push_back({.name = jklL_optstring(l, 2, ""), .domain = d->id});
    return pushAlias(l, false, static_cast<uint32_t>(k.aliasScopes.size() - 1));
}
int bAlias(jkl_State* l)
{
    jklL_checktype(l, 1, JKL_TTABLE);
    jklL_checktype(l, 2, JKL_TFUNCTION);
    const auto list = [&](const char* key) {
        std::vector<uint32_t> ids;
        jkl_getfield(l, 1, key);
        if(!jkl_isnil(l, -1))
        {
            jklL_checktype(l, -1, JKL_TTABLE);
            const int t = jkl_absindex(l, -1);
            for(jkl_Integer i = 1; i <= jklL_len(l, t); ++i)
            {
                jkl_geti(l, t, i);
                ids.push_back(checkAlias(l, -1, false, "jitkc.alias")->id);
                jkl_pop(l, 1);
            }
        }
        jkl_pop(l, 1);
        return ids;
    };
    jkl_pushnil(l);
    while(jkl_next(l, 1) != 0)
    {
        if(jkl_type(l, -2) != JKL_TSTRING
           || ((std::strcmp(jkl_tostring(l, -2), "scope") != 0)
               && (std::strcmp(jkl_tostring(l, -2), "noalias") != 0)))
        {
            return jklL_error(l, "jitkc.alias: options are scope and noalias");
        }
        jkl_pop(l, 1);
    }
    const std::vector<uint32_t> sc = list("scope");
    const std::vector<uint32_t> na = list("noalias");
    Builder& b = currentBuilder(l);
    const std::vector<uint32_t> savedS = b.aliasScopes();
    const std::vector<uint32_t> savedN = b.noaliasScopes();
    b.setAlias(sc, na);
    jkl_settop(l, 2);
    jkl_call(l, 0, JKL_MULTRET);
    b.setAlias(savedS, savedN);
    return jkl_gettop(l) - 1;
}

// ---- buffer resources (address space 8): byte offsets, hardware zero / drop past the records

bool isBuffer(const Value* p)
{
    return p->type.isPointer() && p->type.space == Space::BUFFER;
}

// The integer type a buffer access of `t` moves (same bits): i16, i32 or vec<i32,n>.
Type bufferIntType(jkl_State* l, const Type& t)
{
    const uint32_t bits = scalarBits(t.scalar) * t.lanes;
    if(bits == 16)
    {
        return Type::scalarTy(Scalar::I16);
    }
    if(bits == 32)
    {
        return Type::scalarTy(Scalar::I32);
    }
    if(bits % 32 != 0 || bits > 128)
    {
        jklL_error(l, "buffer access of %s: 16, 32, 64, 96 or 128 bits only", t.str().c_str());
    }
    return Type::vectorTy(Scalar::I32, bits / 32);
}
std::string bufferMangle(const Type& t)
{
    return t.isVector() ? ".v" + std::to_string(t.lanes) + scalarName(t.scalar)
                        : std::string(".") + scalarName(t.scalar);
}

// buf:load(byte_offset, type): llvm.amdgcn.raw.ptr.buffer.load; an offset past the records reads 0.
int bufferLoad(jkl_State* l, Value* rsrc)
{
    Builder& b = currentBuilder(l);
    const Type i32 = Type::scalarTy(Scalar::I32);
    Value* off = toValue(l, 2, &i32);
    if(jkl_isnoneornil(l, 3))
    {
        return jklL_error(l,
                          "buffer load needs a result type: buf:load(byte_offset, \"vec<f16,8>\")");
    }
    const Type t = parseTypeArg(l, 3);
    const Type it = bufferIntType(l, t);
    Value* z = b.constInt(i32, 0);
    Value* r
        = b.intrinsic("llvm.amdgcn.raw.ptr.buffer.load" + bufferMangle(it), it, {rsrc, off, z, z});
    if(it != t)
    {
        r = b.bitcast(r, t);
    }
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}
// buf:store(byte_offset, v): llvm.amdgcn.raw.ptr.buffer.store; an offset past the records is dropped.
int bufferStore(jkl_State* l, Value* rsrc)
{
    Builder& b = currentBuilder(l);
    const Type i32 = Type::scalarTy(Scalar::I32);
    Value* off = toValue(l, 2, &i32);
    Value* v = toValue(l, 3, nullptr);
    const Type it = bufferIntType(l, v->type);
    if(it != v->type)
    {
        v = b.bitcast(v, it);
    }
    Value* z = b.constInt(i32, 0);
    b.intrinsic("llvm.amdgcn.raw.ptr.buffer.store" + bufferMangle(it),
                Type::voidTy(),
                {v, rsrc, off, z, z});
    checkBuilder(l);
    return 0;
}

// p:load(i, [type]) -- vector loads by passing vec<...>; align optional 4th arg
int mLoad(jkl_State* l)
{
    Value* p = toValue(l, 1, nullptr);
    if(isBuffer(p))
    {
        return bufferLoad(l, p);
    }
    Value* at = currentBuilder(l).ptrAdd(p, toValue(l, 2, nullptr));
    const Type t = jkl_isnoneornil(l, 3) ? p->type.elementType() : parseTypeArg(l, 3);
    // 4th argument: an alignment, or options {order =, scope =, md =, align =}; with order it is an
    // atomic load (relaxed / acquire / seq_cst; scope default "agent").
    if(jkl_istable(l, 4))
    {
        uint32_t align = 0;
        jkl_getfield(l, 4, "order");
        const bool atomic = !jkl_isnil(l, -1);
        jkl_pop(l, 1);
        const MemAttrs m = memOpts(l,
                                   4,
                                   "load",
                                   atomic ? Ordering::MONOTONIC : Ordering::NOT_ATOMIC,
                                   atomic ? SyncScope::AGENT : SyncScope::SYSTEM,
                                   " order scope md align range ",
                                   &align);
        // range = {lo, hi}: the loaded integer lies in [lo, hi] (LLVM !range; a violation is undefined).
        bool hasRange = false;
        int64_t lo = 0;
        int64_t hi = 0;
        jkl_getfield(l, 4, "range");
        if(!jkl_isnil(l, -1))
        {
            if(!jkl_istable(l, -1) || jklL_len(l, -1) != 2)
            {
                return jklL_error(l, "load: range must be {lo, hi} (inclusive)");
            }
            if(!t.isScalar() || !t.isIntElem() || t.scalar == Scalar::I1)
            {
                return jklL_error(
                    l, "load: range applies to integer scalar loads, not %s", t.str().c_str());
            }
            jkl_geti(l, -1, 1);
            lo = jklL_checkinteger(l, -1);
            jkl_geti(l, -2, 2);
            hi = jklL_checkinteger(l, -1);
            jkl_pop(l, 2);
            const unsigned bits = scalarBits(t.scalar);
            const int64_t smin = bits == 64 ? INT64_MIN : -(int64_t(1) << (bits - 1));
            const int64_t smax = bits == 64 ? INT64_MAX - 1 : (int64_t(1) << (bits - 1)) - 2;
            if(lo > hi || lo < smin || hi > smax)
            {
                return jklL_error(
                    l,
                    "load: range {%I, %I} is empty or does not fit %s (hi at most %I)",
                    static_cast<jkl_Integer>(lo),
                    static_cast<jkl_Integer>(hi),
                    t.str().c_str(),
                    static_cast<jkl_Integer>(smax));
            }
            hasRange = true;
        }
        jkl_pop(l, 1);
        Value* r = currentBuilder(l).load(at, t, align, m);
        checkBuilder(l);
        if(hasRange)
        {
            Op* op = currentBuilder(l).kernel().ops.back().get();
            op->hasRange = true;
            op->rangeLo = lo;
            op->rangeHi = hi;
        }
        pushValue(l, r);
        return 1;
    }
    const uint32_t align = static_cast<uint32_t>(intArg(l, 4, 0, MAX_ALIGN, "alignment", 0));
    Value* r = currentBuilder(l).load(at, t, align);
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}
int mStore(jkl_State* l)
{
    Value* p = toValue(l, 1, nullptr);
    if(isBuffer(p))
    {
        return bufferStore(l, p);
    }
    Value* at = currentBuilder(l).ptrAdd(p, toValue(l, 2, nullptr));
    const Type et = p->type.elementType();
    Value* v = toValue(l, 3, &et);
    // 4th argument: an alignment, or options {order =, scope =, align =}; with order it is an atomic
    // store (relaxed / release / seq_cst; scope default "agent").
    if(jkl_istable(l, 4))
    {
        uint32_t align = 0;
        jkl_getfield(l, 4, "order");
        const bool atomic = !jkl_isnil(l, -1);
        jkl_pop(l, 1);
        const MemAttrs m = memOpts(l,
                                   4,
                                   "store",
                                   atomic ? Ordering::MONOTONIC : Ordering::NOT_ATOMIC,
                                   atomic ? SyncScope::AGENT : SyncScope::SYSTEM,
                                   " order scope md align ",
                                   &align);
        currentBuilder(l).store(at, v, align, m);
        checkBuilder(l);
        return 0;
    }
    const uint32_t align = static_cast<uint32_t>(intArg(l, 4, 0, MAX_ALIGN, "alignment", 0));
    currentBuilder(l).store(at, v, align);
    checkBuilder(l);
    return 0;
}
int mExtract(jkl_State* l)
{
    Value* r = currentBuilder(l).vecExtract(toValue(l, 1, nullptr),
                                            intArg(l, 2, 0, MAX_LANES - 1, "extract index"));
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}
int mInsert(jkl_State* l)
{
    Value* v = toValue(l, 1, nullptr);
    const Type et = v->type.elementType();
    Value* r = currentBuilder(l).vecInsert(
        v, toValue(l, 3, &et), intArg(l, 2, 0, MAX_LANES - 1, "insert index"));
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}

// ---- jitkc module

int bConst(jkl_State* l)
{
    const Type t = parseTypeArg(l, 1);
    Value* r = t.isFloatElem() ? currentBuilder(l).constFloat(t, jklL_checknumber(l, 2))
                               : currentBuilder(l).constInt(t, jklL_checkinteger(l, 2));
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}
int bThreadId(jkl_State* l)
{
    pushValue(
        l, currentBuilder(l).threadId(static_cast<int>(intArg(l, 1, 0, 2, "thread_id: dim", 0))));
    checkBuilder(l);
    return 1;
}
int bBlockId(jkl_State* l)
{
    pushValue(l,
              currentBuilder(l).blockId(static_cast<int>(intArg(l, 1, 0, 2, "block_id: dim", 0))));
    checkBuilder(l);
    return 1;
}
int bBlockSize(jkl_State* l)
{
    const int d = static_cast<int>(intArg(l, 1, 0, 2, "block_size: dim", 0));
    jkl_pushinteger(l, currentBuilder(l).kernel().workgroupSize[d]);
    return 1;
}
// jitkc.let("name"): a descriptor let marked for the kernel ({"expr", "kernel": "i32" | "i64"}), a
// wave-uniform kernel argument the host evaluates when it packs the arguments.
int bLet(jkl_State* l)
{
    const char* name = jklL_checkstring(l, 1);
    const GenContext* gc = gen(l)->gc;
    const auto it = gc->lets.find(name);
    if(it == gc->lets.end())
    {
        std::string marked;
        for(const auto& [n, v] : gc->lets)
        {
            marked += (marked.empty() ? "" : ", ") + n;
        }
        jklL_error(
            l,
            "jitkc.let: '%s' is not a let marked for the kernel (descriptor \"let\": {\"%s\": "
            "{\"expr\": ..., \"kernel\": \"i32\"}}); marked: %s",
            name,
            name,
            marked.empty() ? "none" : marked.c_str());
    }
    pushValue(l, it->second);
    return 1;
}
int bGlobalId(jkl_State* l)
{
    const int d = static_cast<int>(intArg(l, 1, 0, 2, "global_id: dim", 0));
    Builder& b = currentBuilder(l);
    const Type i32 = Type::scalarTy(Scalar::I32);
    Value* r = b.binary(
        OpKind::ADD,
        b.binary(OpKind::MUL, b.blockId(d), b.constInt(i32, b.kernel().workgroupSize[d])),
        b.threadId(d));
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}
int unaryFn(jkl_State* l, OpKind k)
{
    Value* r = currentBuilder(l).unary(k, toValue(l, 1, nullptr));
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}
int bSqrt(jkl_State* l)
{
    return unaryFn(l, OpKind::SQRT);
}
int bRsqrt(jkl_State* l)
{
    return unaryFn(l, OpKind::RSQRT);
}
int bExp(jkl_State* l)
{
    return unaryFn(l, OpKind::EXP);
}
int bExp2(jkl_State* l)
{
    return unaryFn(l, OpKind::EXP2);
}
int bLog(jkl_State* l)
{
    return unaryFn(l, OpKind::LOG);
}
int bLog2(jkl_State* l)
{
    return unaryFn(l, OpKind::LOG2);
}
int bAbs(jkl_State* l)
{
    return unaryFn(l, OpKind::ABS);
}
int bFloor(jkl_State* l)
{
    return unaryFn(l, OpKind::FLOOR);
}
int bCeil(jkl_State* l)
{
    return unaryFn(l, OpKind::CEIL);
}
int bNot(jkl_State* l)
{
    return unaryFn(l, OpKind::NOT);
}
int bMin(jkl_State* l)
{
    return binop(l, OpKind::MIN);
}
int bMax(jkl_State* l)
{
    return binop(l, OpKind::MAX);
}
int bAnd(jkl_State* l)
{
    return binop(l, OpKind::AND);
}
int bUmin(jkl_State* l)
{
    return binop(l, OpKind::MIN, true);
}
int bUmax(jkl_State* l)
{
    return binop(l, OpKind::MAX, true);
}
int bOr(jkl_State* l)
{
    return binop(l, OpKind::OR);
}
int bFma(jkl_State* l)
{
    Value* a = toValueOrNull(l, 1);
    const Type* like = (a != nullptr) ? &a->type : nullptr;
    Value* r = currentBuilder(l).fma(toValue(l, 1, like), toValue(l, 2, like), toValue(l, 3, like));
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}
int bSelect(jkl_State* l)
{
    Value* a = toValueOrNull(l, 2);
    Value* b = toValueOrNull(l, 3);
    const Type* like = promotionType(a, b);
    Value* r = currentBuilder(l).select(
        toValue(l, 1, nullptr), toValue(l, 2, like), toValue(l, 3, like));
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}
int bCast(jkl_State* l)
{
    return mCast(l);
}
// jitkc.opaque(v): v unchanged, but the optimizer cannot see through it. Keeps a rounding step
// separate, e.g. f32 -> f16 after an fma, which the backend would otherwise fold into one
// v_fma_mixlo_f16 rounding (a different result in ~1 of 2000 near-halfway cases).
// jitkc.opaque(v, "s") keeps v in an SGPR ("=s,0"); jitkc.opaque(v, reg, false) drops the side effect
// (a movable empty asm: an optimization barrier the scheduler may still move).
int bOpaque(jkl_State* l)
{
    std::string rc = jklL_optstring(l, 2, "v");
    const bool se = jkl_isnoneornil(l, 3) || jkl_toboolean(l, 3) != 0;
    Value* r = currentBuilder(l).opaque(toValue(l, 1, nullptr), rc.size() == 1 ? rc[0] : '?', se);
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}
int bBitcast(jkl_State* l)
{
    return mBitcast(l);
}
int bSplat(jkl_State* l)
{
    Value* r = currentBuilder(l).vecSplat(
        toValue(l, 1, nullptr), static_cast<uint32_t>(intArg(l, 2, 1, MAX_LANES, "splat: lanes")));
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}
int bVec(jkl_State* l)
{
    const int n = jkl_gettop(l);
    std::vector<Value*> elems;
    Value* first = toValueOrNull(l, 1);
    for(int i = 1; i <= n; ++i)
    {
        elems.push_back(toValue(l, i, (first != nullptr) ? &first->type : nullptr));
    }
    Value* r = currentBuilder(l).vecBuild(elems);
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}
// jitkc.barrier([scope]): scope "all" (default) orders every address space; "lds" only orders LDS,
// which avoids the L0 invalidate a workgroup-scope acquire costs on gfx10+ in WGP mode; "wave"
// orders one wave's memory ops across its lanes (LDS exchange inside a wave), with no s_barrier.
int bBarrier(jkl_State* l)
{
    const std::string scope = jklL_optstring(l, 1, "all");
    if(scope == "wave")
    {
        currentBuilder(l).waveBarrier();
        checkBuilder(l);
        return 0;
    }
    if(scope == "lds_nowait")
    {
        // s_barrier after an LDS-only wait (lgkmcnt / dscnt), no vmcnt: buffer/global->LDS DMA stays in
        // flight across it (CK Tile block_sync_lds). An empty asm with a memory
        // clobber on each side keeps the compiler from moving memory accesses across the barrier (the
        // s_barrier intrinsic does not touch memory). Targets without the back-off barrier (gfx906,
        // gfx908) still drain every counter before s_barrier: their hardware needs it.
        Builder& b = currentBuilder(l);
        b.inlineAsm("", "~{memory}", Type::voidTy(), {}, true);
        emitWait(l, -1, 0, -1, -1);
        b.intrinsic("llvm.amdgcn.s.barrier", Type::voidTy(), {});
        b.inlineAsm("", "~{memory}", Type::voidTy(), {}, true);
        checkBuilder(l);
        return 0;
    }
    if(scope != "all" && scope != "lds")
    {
        return jklL_error(
            l,
            R"(barrier: scope must be "all", "lds", "lds_nowait" or "wave" (got '%s'))",
            scope.c_str());
    }
    currentBuilder(l).barrier(scope == "lds");
    checkBuilder(l);
    return 0;
}
int bRet(jkl_State* l)
{
    currentBuilder(l).ret();
    checkBuilder(l);
    return 0;
}
// jitkc.lds(T, count [, {name = "..."}]): a static LDS array. Unnamed arrays are named by allocation order
// (__jitkc_lds_0, _1, ...), so where the call sits never changes the code object; a name gives a stable
// identity independent of the allocation order. Allowed anywhere, also inside if/for
// bodies and device functions: the array is static either way.
int bLds(jkl_State* l)
{
    const Type t = parseTypeArg(l, 1);
    std::string name;
    if(!jkl_isnoneornil(l, 3))
    {
        jklL_checktype(l, 3, JKL_TTABLE);
        jkl_pushnil(l);
        while(jkl_next(l, 3) != 0)
        {
            if(jkl_type(l, -2) != JKL_TSTRING || (std::strcmp(jkl_tostring(l, -2), "name") != 0))
            {
                return jklL_error(l, "jitkc.lds: the only option is name");
            }
            name = jklL_checkstring(l, -1);
            jkl_pop(l, 1);
        }
    }
    Value* r = currentBuilder(l).ldsAlloc(t.scalar, jklL_checkinteger(l, 2), name);
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}
int bAtomicAdd(jkl_State* l)
{
    Value* p = toValue(l, 1, nullptr);
    const Type et = p->type.elementType();
    Value* r = currentBuilder(l).atomicAdd(p, toValue(l, 2, &et));
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}
int bIntrinsic(jkl_State* l)
{
    const char* name = jklL_checkstring(l, 1);
    // "{i32,i32}": a struct of N fields of one scalar type, returned to the kernel as vec<i32,N>.
    std::string rts = jklL_checkstring(l, 2);
    bool structResult = false;
    Type rt;
    if(!rts.empty() && rts.front() == '{' && rts.back() == '}')
    {
        std::vector<std::string> fs;
        std::string cur;
        for(const char c : rts.substr(1, rts.size() - 2))
        {
            if(c == ' ')
            {
                continue;
            }
            if(c == ',')
            {
                fs.push_back(cur), cur.clear();
            }
            else
            {
                cur += c;
            }
        }
        fs.push_back(cur);
        auto s0 = parseType(fs[0]);
        for(const std::string& f : fs)
        {
            if(fs.size() < 2 || !s0 || !s0->isScalar() || parseType(f) != s0)
            {
                jklL_error(
                    l,
                    "intrinsic: struct result '%s' must list two or more fields of one scalar type",
                    rts.c_str());
            }
        }
        rt = Type::vectorTy(s0->scalar, static_cast<uint32_t>(fs.size()));
        structResult = true;
    }
    else
    {
        rt = parseTypeArg(l, 2);
    }
    std::vector<Value*> args;
    for(int i = 3; i <= jkl_gettop(l); ++i)
    {
        args.push_back(toValue(l, i, nullptr));
    }
    Value* r = currentBuilder(l).intrinsic(name, rt, args, structResult);
    checkBuilder(l);
    if(r == nullptr)
    {
        return 0;
    }
    pushValue(l, r);
    return 1;
}

// jitkc.buffer(ptr, bytes): a buffer resource over `bytes` bytes from a global pointer (records =
// bytes, raw addressing). Loads past the records read zero and stores past them are dropped, so
// padding and tile tails need no select or branch: pass an offset >= bytes (e.g. 0x7fffffff).
// The flags word (DWORD3) is the target table's buffer_rsrc_word3, as in std.buffer; the base
// must be wave-uniform. The constructor's spelling follows LLVM like std.buffer: .p1 with an i32
// record count up to LLVM 20, .p8.p1 with i64 from LLVM 21.
int bBuffer(jkl_State* l)
{
    Builder& b = currentBuilder(l);
    Value* p = toValue(l, 1, nullptr);
    if(!p->type.isPointer() || p->type.space != Space::GLOBAL)
    {
        return jklL_error(
            l, "jitkc.buffer: expected a global pointer, got %s", p->type.str().c_str());
    }
    const Type i32 = Type::scalarTy(Scalar::I32);
    Value* bytes = toValue(l, 2, &i32);
    const desc::TargetInfo* ti = desc::findTarget(gen(l)->gc->target);
    if(ti == nullptr)
    {
        return jklL_error(
            l, "jitkc.buffer: %s", desc::unknownTargetError(gen(l)->gc->target).c_str());
    }
    const bool p8 = gen(l)->gc->llvmVersion[0] >= 21;
    const Type nt = Type::scalarTy(p8 ? Scalar::I64 : Scalar::I32);
    if(bytes->type != nt)
    {
        bytes = b.cast(bytes, nt);
    }
    Value* r
        = b.intrinsic(p8 ? "llvm.amdgcn.make.buffer.rsrc.p8.p1" : "llvm.amdgcn.make.buffer.rsrc.p1",
                      Type::pointerTy(Scalar::I8, Space::BUFFER),
                      {p,
                       b.constInt(Type::scalarTy(Scalar::I16), 0),
                       bytes,
                       b.constInt(i32, ti->bufferRsrcWord3)});
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}

// jitkc.autovectorize(on): LLVM's SLP and loop vectorizers for this kernel (default on). Off keeps
// the kernel's own scalar/vector shapes and op order, e.g. when SLP packs per-channel fmas into
// vectors and so drags them across the kernel's sched.barrier fences.
int bAutovectorize(jkl_State* l)
{
    currentBuilder(l).kernel().autoVectorize = (jkl_toboolean(l, 1) != 0);
    return 0;
}

// jitkc.flat_workgroup_min(n): the minimum of the kernel's amdgpu-flat-work-group-size ("n,N" with N
// from launch.workgroup; default "N,N"). 1 <= n <= N. LLVM's occupancy and scheduling heuristics
// read the minimum, so it reaches the ISA.
int bFlatWorkgroupMin(jkl_State* l)
{
    const jkl_Integer n = jklL_checkinteger(l, 1);
    if(n < 1 || n > 1024)
    {
        return jklL_error(
            l, "jitkc.flat_workgroup_min: n must be in [1, 1024], got %d", static_cast<int>(n));
    }
    currentBuilder(l).kernel().flatWorkgroupMin = static_cast<uint32_t>(n);
    return 0;
}

// jitkc.block_order(mode): "program" lays out an if's merge block and a loop's exit block after the
// body's blocks (source order, as clang emits them); "default" keeps jitkc's layout,
// where they come before the body. Changes the ISA, not the semantics.
int bBlockOrder(jkl_State* l)
{
    const std::string m = jklL_checkstring(l, 1);
    if(m != "program" && m != "default")
    {
        return jklL_error(
            l, R"(jitkc.block_order: mode must be "program" or "default", got "%s")", m.c_str());
    }
    currentBuilder(l).kernel().programOrderBlocks = m == "program";
    return 0;
}

// "jitkc.break_ (at k.jitkc:12)": the exit op that ends a body, for diagnostics.
std::string exitText(const Op* t)
{
    return std::string("jitkc.") + (t->kind == OpKind::BREAK ? "break_" : "continue_")
           + (t->loc.empty() ? "" : " (at " + t->loc + ")");
}

// jitkc.if_ with an else body where one or both bodies end in jitkc.break_ / jitkc.continue_: such a body
// returns nothing, and the other body's values (at top + 1 + nThen.., or top + 1..) give the results.
int ifWithExit(jkl_State* l,
               int top,
               int nThen,
               int nElse,
               const Op* thenExit,
               const Op* elseExit,
               const std::string& bodies)
{
    for(int side = 0; side < 2; ++side)
    {
        const Op* t = (side != 0) ? elseExit : thenExit;
        const int n = (side != 0) ? nElse : nThen;
        if((t != nullptr) && n > 0)
        {
            return jklL_error(
                l,
                "jitkc.if_: the %s body ends in %s but also returns %d value(s); a body "
                "that ends in break_ or continue_ returns nothing%s",
                (side != 0) ? "else" : "then",
                exitText(t).c_str(),
                n,
                bodies.c_str());
        }
    }
    const int n = (thenExit != nullptr) ? nElse : nThen;
    std::vector<Value*> vals(n);
    for(int i = 0; i < n; ++i)
    {
        const int idx = top + 1 + i;
        vals[i] = toValueOrNull(l, idx);
        if(vals[i] == nullptr && jkl_isboolean(l, idx))
        {
            vals[i] = toValue(l, idx, nullptr);
        }
        if(vals[i] == nullptr)
        {
            return jklL_error(l,
                              "jitkc.if_: result #%d is a %s, not a device value (the other body "
                              "ends in %s and gives no type: use jitkc.const(T, v))%s",
                              i + 1,
                              jklL_typename(l, idx),
                              exitText((thenExit != nullptr) ? thenExit : elseExit).c_str(),
                              bodies.c_str());
        }
    }
    jkl_settop(l, top);
    const std::vector<Value*> none;
    const std::vector<Value*> results = currentBuilder(l).endIf(
        (thenExit != nullptr) ? none : vals, (thenExit != nullptr) ? vals : none);
    if(!currentBuilder(l).ok())
    {
        return jklL_error(l, "%s%s", currentBuilder(l).error().c_str(), bodies.c_str());
    }
    jklL_checkstack(l, static_cast<int>(results.size()), "jitkc.if_: too many results");
    for(Value* r : results)
    {
        pushValue(l, r);
    }
    return static_cast<int>(results.size());
}

// jitkc.if_(cond, then_fn [, else_fn])
// local a, b = jitkc.if_(cond, function() return x, y end, function() return z, w end): an if with
// results (scf.if, the counterpart of for_'s iter_args). Both bodies return the same number of values,
// pairwise of one type (a number takes the other body's type); the call returns one value per pair, an
// if.end phi each, created in return order. Bodies that return nothing give a plain if.
int bIf(jkl_State* l)
{
    Value* c = toValue(l, 1, nullptr);
    jklL_checktype(l, 2, JKL_TFUNCTION);
    const bool hasElse = !jkl_isnoneornil(l, 3);
    if(hasElse)
    {
        jklL_checktype(l, 3, JKL_TFUNCTION);
    }
    jkl_settop(l, 3);
    currentBuilder(l).beginIf(c);
    checkBuilder(l);
    auto bodyLines = [&](int fn) {
        jkl_Debug ar;
        jkl_pushvalue(l, fn);
        jkl_getinfo(l, ">S", &ar);
        return std::string(ar.short_src) + ":" + std::to_string(ar.linedefined) + "-"
               + std::to_string(ar.lastlinedefined);
    };
    const auto bodies = [&] {
        return " (then body: " + bodyLines(2)
               + (hasElse ? ", else body: " + bodyLines(3) : std::string()) + ")";
    };
    const int top = jkl_gettop(l);
    jkl_pushvalue(l, 2);
    jkl_call(l, 0, JKL_MULTRET);
    const int nThen = jkl_gettop(l) - top;
    // A body that ends in jitkc.break_ / jitkc.continue_ returns nothing; the other body's values give the
    // results.
    const Op* thenExit = currentBuilder(l).terminator();
    if(!hasElse)
    {
        for(int i = 1; i <= nThen; ++i)
        {
            if(toValueOrNull(l, top + i) != nullptr)
            {
                return jklL_error(l,
                                  "jitkc.if_: the then body returns %d value(s) but the if has no "
                                  "else body (an if with "
                                  "results takes one value from each body)%s",
                                  nThen,
                                  bodies().c_str());
            }
        }
        jkl_settop(l, top);
        currentBuilder(l).endIf();
        checkBuilder(l);
        return 0;
    }
    currentBuilder(l).beginElse();
    checkBuilder(l);
    jkl_pushvalue(l, 3);
    jkl_call(l, 0, JKL_MULTRET);
    const int nElse = jkl_gettop(l) - top - nThen;
    const Op* elseExit = currentBuilder(l).terminator();
    if(nThen == 0 && nElse == 0)
    {
        currentBuilder(l).endIf();
        checkBuilder(l);
        return 0;
    }
    if((thenExit != nullptr) || (elseExit != nullptr))
    {
        return ifWithExit(l, top, nThen, nElse, thenExit, elseExit, bodies());
    }
    if(nThen != nElse)
    {
        return jklL_error(l,
                          "jitkc.if_: the then body returns %d value(s) but the else body %d (one "
                          "value per result from "
                          "each body, in order)%s",
                          nThen,
                          nElse,
                          bodies().c_str());
    }
    std::vector<Value*> tv(nThen);
    std::vector<Value*> ev(nThen);
    for(int i = 0; i < nThen; ++i)
    {
        const int ti = top + 1 + i;
        const int ei = top + 1 + nThen + i;
        tv[i] = toValueOrNull(l, ti);
        ev[i] = toValueOrNull(l, ei);
        for(int side = 0; side < 2; ++side)
        {
            const int idx = (side != 0) ? ei : ti;
            Value*& mine = (side != 0) ? ev[i] : tv[i];
            Value* other = (side != 0) ? tv[i] : ev[i];
            if(mine != nullptr)
            {
                continue;
            }
            if(jkl_type(l, idx) != JKL_TNUMBER && !jkl_isboolean(l, idx))
            {
                return jklL_error(
                    l,
                    "jitkc.if_: the %s body's return value #%d is a %s, not a device value%s",
                    (side != 0) ? "else" : "then",
                    i + 1,
                    jklL_typename(l, idx),
                    bodies().c_str());
            }
            if((other == nullptr) && !jkl_isboolean(l, idx))
            {
                return jklL_error(
                    l,
                    "jitkc.if_: result #%d is a number in both bodies; a number has no "
                    "type (use jitkc.const(T, v))%s",
                    i + 1,
                    bodies().c_str());
            }
        }
        // A number (or boolean) takes the other body's type; a boolean alone is i1.
        if(tv[i] == nullptr)
        {
            tv[i] = toValue(l, ti, (ev[i] != nullptr) ? &ev[i]->type : nullptr);
        }
        if(ev[i] == nullptr)
        {
            ev[i] = toValue(l, ei, &tv[i]->type);
        }
    }
    jkl_settop(l, top);
    const std::vector<Value*> results = currentBuilder(l).endIf(tv, ev);
    if(!currentBuilder(l).ok())
    {
        return jklL_error(l, "%s%s", currentBuilder(l).error().c_str(), bodies().c_str());
    }
    jklL_checkstack(l, static_cast<int>(results.size()), "jitkc.if_: too many results");
    for(Value* r : results)
    {
        pushValue(l, r);
    }
    return static_cast<int>(results.size());
}

// The options table of jitkc.for_ at idx (absent or nil: none): {unroll = n | false | "full"}. Returns the
// loop's Op::unroll: a count n (1..UNROLL_MAX_COUNT; 1 = never unroll, as false), UNROLL_FULL for "full", or
// UNROLL_DEFAULT (LLVM decides) when absent.
int32_t forOptions(jkl_State* l, int idx)
{
    if(jkl_isnoneornil(l, idx))
    {
        return UNROLL_DEFAULT;
    }
    if(!jkl_istable(l, idx))
    {
        jklL_error(l,
                   "jitkc.for_: argument %d after the body must be an options table ({unroll = "
                   "...}), got %s",
                   idx,
                   jklL_typename(l, idx));
        return UNROLL_DEFAULT;
    }
    int32_t unroll = UNROLL_DEFAULT;
    jkl_pushnil(l);
    while(jkl_next(l, idx) != 0)
    {
        if(jkl_type(l, -2) != JKL_TSTRING || std::strcmp(jkl_tostring(l, -2), "unroll") != 0)
        {
            jklL_error(l, "jitkc.for_: unknown option (the only option is unroll)");
            return UNROLL_DEFAULT;
        }
        if(jkl_isboolean(l, -1) && jkl_toboolean(l, -1) == 0)
        {
            unroll = 1;
        }
        else if(jkl_type(l, -1) == JKL_TSTRING && std::strcmp(jkl_tostring(l, -1), "full") == 0)
        {
            unroll = UNROLL_FULL;
        }
        else if(jkl_isinteger(l, -1) != 0 && jkl_tointeger(l, -1) >= 1
                && jkl_tointeger(l, -1) <= UNROLL_MAX_COUNT)
        {
            unroll = static_cast<int32_t>(jkl_tointeger(l, -1));
        }
        else
        {
            jklL_error(
                l,
                "jitkc.for_: unroll must be a count 1..%d (1: never unroll), false (never) or "
                "\"full\"",
                static_cast<int>(UNROLL_MAX_COUNT));
            return UNROLL_DEFAULT;
        }
        jkl_pop(l, 1);
    }
    return unroll;
}

// jitkc.for_(lo, hi, step, function(i) ... end [, opts]): device loop, i from lo while i < hi.
// jitkc.for_(lo, hi, step, {init1, init2, ...}, function(i, c1, c2, ...) ... return n1, n2, ... end [, opts])
//   -> f1, f2, ...: explicit loop-carried values (iter_args, as MLIR's scf.for). The body gets the
//   current values and returns the next ones; the call returns the values after the last iteration
//   (the inits when the loop runs zero times). Each carried value is one header phi, created in the
//   order of the init table, right after the induction variable's.
// opts: {unroll = n | false | "full"}, clang's #pragma unroll n / nounroll / unroll for this loop (forOptions).
int bFor(jkl_State* l)
{
    Value* lo = toValueOrNull(l, 1);
    Value* hi = toValueOrNull(l, 2);
    const Type* like = promotionType(lo, hi);
    Value* vlo = toValue(l, 1, like);
    Value* vhi = toValue(l, 2, like);
    Value* vst = toValue(l, 3, like);
    if(!jkl_istable(l, 4))
    {
        jklL_checktype(l, 4, JKL_TFUNCTION);
        const int32_t unroll = forOptions(l, 5);
        Value* iv = currentBuilder(l).beginFor(vlo, vhi, vst, {}, nullptr, unroll);
        checkBuilder(l);
        jkl_pushvalue(l, 4);
        pushValue(l, iv);
        jkl_call(l, 1, 0);
        currentBuilder(l).endFor();
        checkBuilder(l);
        return 0;
    }
    if(!jkl_isfunction(l, 5))
    {
        return jklL_error(
            l,
            "jitkc.for_: with an iter_args table (argument 4), argument 5 must be the "
            "body function, got %s",
            jklL_typename(l, 5));
    }
    const jkl_Integer n = jklL_len(l, 4);
    if(n < 1 || n > 4096)
    {
        return jklL_error(l,
                          "jitkc.for_: the iter_args table must hold 1..4096 device values, got %d",
                          static_cast<int>(n));
    }
    std::vector<Value*> inits;
    for(jkl_Integer i = 1; i <= n; ++i)
    {
        jkl_geti(l, 4, i);
        Value* x = toValueOrNull(l, -1);
        if(x == nullptr)
        {
            return jklL_error(l,
                              "jitkc.for_: iter_args init #%d must be a device value (got %s; a "
                              "number has no type: use jitkc.const(T, n))",
                              static_cast<int>(i),
                              jklL_typename(l, -1));
        }
        jkl_pop(l, 1);
        inits.push_back(x);
    }
    const int32_t unroll = forOptions(l, 6);
    std::vector<Value*> carried;
    Value* iv = currentBuilder(l).beginFor(vlo, vhi, vst, inits, &carried, unroll);
    checkBuilder(l);
    const int top = jkl_gettop(l);
    jklL_checkstack(l, static_cast<int>(carried.size()) + 2, "jitkc.for_: too many carried values");
    jkl_pushvalue(l, 5);
    pushValue(l, iv);
    for(Value* c : carried)
    {
        pushValue(l, c);
    }
    jkl_call(l, 1 + static_cast<int>(carried.size()), JKL_MULTRET);
    const int nret = jkl_gettop(l) - top;
    std::vector<Value*> yields;
    for(int i = 1; i <= nret; ++i)
    {
        const int idx = top + i;
        Value* y = toValueOrNull(l, idx);
        if((y == nullptr) && (jkl_isnumber(l, idx) != 0)
           && static_cast<size_t>(i) <= carried.size())
        {
            y = toValue(l, idx, &carried[i - 1]->type); // a number takes its carried value's type
        }
        if(y == nullptr)
        {
            return jklL_error(l,
                              "jitkc.for_: the body's return value #%d is a %s, not a device value",
                              i,
                              jklL_typename(l, idx));
        }
        yields.push_back(y);
    }
    jkl_settop(l, top);
    const std::vector<Value*> results = currentBuilder(l).endFor(yields);
    if(!currentBuilder(l).ok())
    {
        jkl_Debug ar;
        jkl_pushvalue(l, 5);
        jkl_getinfo(l, ">S", &ar);
        return jklL_error(l,
                          "%s (loop body: %s:%d-%d)",
                          currentBuilder(l).error().c_str(),
                          ar.short_src,
                          ar.linedefined,
                          ar.lastlinedefined);
    }
    jklL_checkstack(l, static_cast<int>(results.size()), "jitkc.for_: too many carried values");
    for(Value* r : results)
    {
        pushValue(l, r);
    }
    return static_cast<int>(results.size());
}

// "<file>:<first>-<last>" of the jkl function at idx, for diagnostics naming a loop's bodies.
std::string fnLines(jkl_State* l, int idx)
{
    jkl_Debug ar;
    jkl_pushvalue(l, idx);
    jkl_getinfo(l, ">S", &ar);
    return std::string(ar.short_src) + ":" + std::to_string(ar.linedefined) + "-"
           + std::to_string(ar.lastlinedefined);
}

// jitkc.while_(cond_fn, body_fn): device loop, test at the top: cond_fn() returns an i1 (or a jkl boolean);
// while it is true, body_fn() runs.
// jitkc.while_({init1, ...}, cond_fn(c1, ...), body_fn(c1, ...) -> n1, ...) -> f1, ...: explicit
//   loop-carried values (as MLIR's scf.while; for_'s iter_args): both functions get the current values, the body
//   returns the next ones, and the call returns the values after the loop (the inits when it runs zero times,
//   a jitkc.break_'s values when one leaves it). Each carried value is one header phi, created in the order of
//   the init table. The condition function may build code; it runs once per test.
int bWhile(jkl_State* l)
{
    const bool carriedForm = jkl_istable(l, 1);
    const int condIdx = carriedForm ? 2 : 1;
    const int bodyIdx = condIdx + 1;
    if(!jkl_isfunction(l, condIdx) || !jkl_isfunction(l, bodyIdx))
    {
        return jklL_error(
            l,
            "jitkc.while_: expected (cond_fn, body_fn) or ({init...}, cond_fn, body_fn), "
            "got a %s and a %s",
            jklL_typename(l, condIdx),
            jklL_typename(l, bodyIdx));
    }
    jkl_settop(l, bodyIdx);
    std::vector<Value*> inits;
    if(carriedForm)
    {
        const jkl_Integer n = jklL_len(l, 1);
        if(n < 1 || n > 4096)
        {
            return jklL_error(
                l,
                "jitkc.while_: the init table must hold 1..4096 device values, got %d",
                static_cast<int>(n));
        }
        for(jkl_Integer i = 1; i <= n; ++i)
        {
            jkl_geti(l, 1, i);
            Value* x = toValueOrNull(l, -1);
            if(x == nullptr)
            {
                return jklL_error(l,
                                  "jitkc.while_: init #%d must be a device value (got %s; a number "
                                  "has no type: use jitkc.const(T, n))",
                                  static_cast<int>(i),
                                  jklL_typename(l, -1));
            }
            jkl_pop(l, 1);
            inits.push_back(x);
        }
    }
    Builder& b = currentBuilder(l);
    const std::vector<Value*> condArgs = b.beginWhile(inits);
    checkBuilder(l);
    const int top = jkl_gettop(l);
    jklL_checkstack(
        l, static_cast<int>(condArgs.size()) + 2, "jitkc.while_: too many carried values");
    jkl_pushvalue(l, condIdx);
    for(Value* c : condArgs)
    {
        pushValue(l, c);
    }
    jkl_call(l, static_cast<int>(condArgs.size()), JKL_MULTRET);
    const int ncond = jkl_gettop(l) - top;
    if(ncond != 1)
    {
        return jklL_error(l,
                          "jitkc.while_: the condition must return exactly one value, an i1 device "
                          "value (got %d) (loop condition: %s)",
                          ncond,
                          fnLines(l, condIdx).c_str());
    }
    Value* cond = jkl_isboolean(l, -1) ? toValue(l, -1, nullptr) : toValueOrNull(l, -1);
    if(cond == nullptr)
    {
        return jklL_error(l,
                          "jitkc.while_: the condition returned a %s, not an i1 device value (loop "
                          "condition: %s)",
                          jklL_typename(l, -1),
                          fnLines(l, condIdx).c_str());
    }
    jkl_settop(l, top);
    const std::vector<Value*> bodyArgs = b.beginWhileBody(cond);
    if(!b.ok())
    {
        return jklL_error(
            l, "%s (loop condition: %s)", b.error().c_str(), fnLines(l, condIdx).c_str());
    }
    jklL_checkstack(
        l, static_cast<int>(bodyArgs.size()) + 2, "jitkc.while_: too many carried values");
    jkl_pushvalue(l, bodyIdx);
    for(Value* c : bodyArgs)
    {
        pushValue(l, c);
    }
    jkl_call(l, static_cast<int>(bodyArgs.size()), JKL_MULTRET);
    const int nret = jkl_gettop(l) - top;
    std::vector<Value*> yields;
    for(int i = 1; i <= nret; ++i)
    {
        const int idx = top + i;
        Value* y = toValueOrNull(l, idx);
        if((y == nullptr) && (jkl_isnumber(l, idx) != 0 || jkl_isboolean(l, idx))
           && static_cast<size_t>(i) <= bodyArgs.size())
        {
            y = toValue(l, idx, &bodyArgs[i - 1]->type); // a number takes its carried value's type
        }
        if(y == nullptr)
        {
            return jklL_error(
                l,
                "jitkc.while_: the body's return value #%d is a %s, not a device value "
                "(loop body: %s)",
                i,
                jklL_typename(l, idx),
                fnLines(l, bodyIdx).c_str());
        }
        yields.push_back(y);
    }
    jkl_settop(l, top);
    const std::vector<Value*> results = b.endWhile(yields);
    if(!b.ok())
    {
        return jklL_error(l, "%s (loop body: %s)", b.error().c_str(), fnLines(l, bodyIdx).c_str());
    }
    jklL_checkstack(l, static_cast<int>(results.size()), "jitkc.while_: too many carried values");
    for(Value* r : results)
    {
        pushValue(l, r);
    }
    return static_cast<int>(results.size());
}

// jitkc.break_(v...) / jitkc.continue_(v...): leave the innermost enclosing jitkc.for_ / jitkc.while_ body (also
// from inside jitkc.if_ bodies in it), or start its next iteration. With carried values, break_ passes the
// loop's results and continue_ the next iteration's values: one per carried value, in init order (numbers and
// booleans take the carried value's type). The exit ends the body: code after it in the same body is a
// diagnostic, and a body that ends in one returns nothing.
int loopExitCall(jkl_State* l, OpKind k)
{
    Builder& b = currentBuilder(l);
    std::vector<Type> types;
    if(!b.loopExitTypes(k, &types))
    {
        checkBuilder(l);
    }
    const char* what = k == OpKind::BREAK ? "jitkc.break_" : "jitkc.continue_";
    const int n = jkl_gettop(l);
    std::vector<Value*> vals;
    for(int i = 1; i <= n; ++i)
    {
        Value* v = toValueOrNull(l, i);
        if((v == nullptr) && (jkl_isnumber(l, i) != 0 || jkl_isboolean(l, i)))
        {
            v = toValue(l, i, static_cast<size_t>(i) <= types.size() ? &types[i - 1] : nullptr);
        }
        if(v == nullptr)
        {
            return jklL_error(
                l, "%s: value #%d is a %s, not a device value", what, i, jklL_typename(l, i));
        }
        vals.push_back(v);
    }
    b.loopExit(k, vals);
    checkBuilder(l);
    return 0;
}
int bBreak(jkl_State* l)
{
    return loopExitCall(l, OpKind::BREAK);
}
int bContinue(jkl_State* l)
{
    return loopExitCall(l, OpKind::CONTINUE);
}

// jitkc.var(type [, init]) -> mutable device variable with :get() / :set(v)
int bVar(jkl_State* l)
{
    const Type t = parseTypeArg(l, 1);
    Value* p = currentBuilder(l).varAlloc(t);
    checkBuilder(l);
    if(!jkl_isnoneornil(l, 2))
    {
        Value* init = toValue(l, 2, &t);
        currentBuilder(l).store(p, init);
        checkBuilder(l);
    }
    auto** ud = static_cast<Value**>(jkl_newuserdatauv(l, sizeof(Value*), 0));
    *ud = p;
    jklL_setmetatable(l, kVarMT);
    return 1;
}
Value* varPtr(jkl_State* l)
{
    return *static_cast<Value**>(jklL_checkudata(l, 1, kVarMT));
}
int vGet(jkl_State* l)
{
    Value* p = varPtr(l);
    const Type t
        = p->type.lanes > 1 ? Type::vectorTy(p->type.scalar, p->type.lanes) : p->type.elementType();
    Value* r = currentBuilder(l).load(p, t);
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}
int vSet(jkl_State* l)
{
    Value* p = varPtr(l);
    const Type t
        = p->type.lanes > 1 ? Type::vectorTy(p->type.scalar, p->type.lanes) : p->type.elementType();
    currentBuilder(l).store(p, toValue(l, 2, &t));
    checkBuilder(l);
    return 0;
}

// jitkc.prologue(name, v, {coord = value, ...} [, valid]) / jitkc.epilogue(...): fusion hook points
// declared in the descriptor. Identity when no fusion is attached.
int hookCall(jkl_State* l)
{
    const char* name = jklL_checkstring(l, 1);
    if(currentBuilder(l).currentFunc() != FUNC_KERNEL)
    {
        return jklL_error(l,
                          "hook '%s': fusion hooks are kernel-level (their operands are kernel "
                          "params); call the hook in the "
                          "kernel on the value a device function returns",
                          name);
    }
    Value* v = toValue(l, 2, nullptr);
    jklL_checktype(l, 3, JKL_TTABLE);
    std::map<std::string, Value*> coords;
    jkl_pushnil(l);
    while(jkl_next(l, 3) != 0)
    {
        if(jkl_type(l, -2) != JKL_TSTRING)
        {
            return jklL_error(l, "hook '%s': coordinates must be a table keyed by name", name);
        }
        const std::string key = jkl_tostring(l, -2);
        const Type i32 = Type::scalarTy(Scalar::I32);
        coords[key] = toValue(l, -1, &i32);
        jkl_pop(l, 1);
    }
    Value* valid = jkl_isnoneornil(l, 4) ? nullptr : toValue(l, 4, nullptr);
    Value* r = gen(l)->gc->hook(name, v, coords, valid);
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}

// jitkc.epilogue(name, v, coords [, valid]) -> v', contrib. contrib lists the terminal reductions the fusion
// request asks for at this hook, as {value, op, axes, output} entries the block reduces over its own layout
// The fusion request format (v0) has no terminal reductions, so contrib is always empty
// until the request format gains them (fusion v1, a user decision).
int hookEpilogue(jkl_State* l)
{
    hookCall(l);
    jkl_newtable(l);
    return 2;
}

// jitkc.hooks() -> the descriptor's fusion hooks, in declaration order and by name:
// {name, kind = "prologue"|"epilogue", param, coords = {...}, vector_axis, compute, requested, reduce = {}}.
// requested: this compile's fusion request attaches a chain to the hook. A block checks that the hook
// it was given exists (fail closed) and skips work nobody asked for.
int bHooks(jkl_State* l)
{
    GenContext* gc = gen(l)->gc;
    jkl_newtable(l);
    if(gc->hookDecls == nullptr)
    {
        return 1;
    }
    int i = 0;
    for(const fusion::HookDecl& h : *gc->hookDecls)
    {
        jkl_newtable(l);
        jkl_pushstring(l, h.name.c_str());
        jkl_setfield(l, -2, "name");
        jkl_pushstring(l, h.prologue ? "prologue" : "epilogue");
        jkl_setfield(l, -2, "kind");
        jkl_pushstring(l, h.param.c_str());
        jkl_setfield(l, -2, "param");
        jkl_newtable(l);
        for(size_t c = 0; c < h.coords.size(); ++c)
        {
            jkl_pushstring(l, h.coords[c].c_str());
            jkl_rawseti(l, -2, static_cast<jkl_Integer>(c) + 1);
        }
        jkl_setfield(l, -2, "coords");
        if(!h.vectorAxis.empty())
        {
            jkl_pushstring(l, h.vectorAxis.c_str());
            jkl_setfield(l, -2, "vector_axis");
        }
        jkl_pushstring(l, scalarName(h.compute));
        jkl_setfield(l, -2, "compute");
        bool requested = false;
        if(gc->fusionRequest != nullptr)
        {
            if(const auto it = gc->fusionRequest->hooks.find(h.name);
               it != gc->fusionRequest->hooks.end())
            {
                requested = !it->second.empty();
            }
        }
        jkl_pushboolean(l, static_cast<int>(requested));
        jkl_setfield(l, -2, "requested");
        jkl_newtable(l); // terminal reductions: none in fusion v0
        jkl_setfield(l, -2, "reduce");
        jkl_pushvalue(l, -1);
        jkl_rawseti(l, -3, ++i);
        jkl_setfield(l, -2, h.name.c_str());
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
        static constexpr auto ALLOWED = std::to_array<const char*>(
            {"cumode", "real-true16", "unaligned-access-mode", "precise-memory"});
        size_t pos = 0;
        while(pos <= val.size())
        {
            const size_t comma = val.find(',', pos);
            std::string f
                = val.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            bool ok = f.size() > 1 && (f[0] == '+' || f[0] == '-');
            if(ok)
            {
                ok = false;
                for(const char* a : ALLOWED)
                {
                    ok |= f.compare(1, std::string::npos, a) == 0;
                }
            }
            if(!ok)
            {
                return "target-features entry '" + f
                       + "' is not allowed (allowed: +/-cumode, +/-real-true16, "
                         "+/-unaligned-access-mode, "
                         "+/-precise-memory; wave size and ISA come from the target)";
            }
            if(comma == std::string::npos)
            {
                break;
            }
            pos = comma + 1;
        }
        return {};
    }
    if(key == "amdgpu-flat-work-group-size")
    {
        return "amdgpu-flat-work-group-size is set from the descriptor's launch.workgroup";
    }
    // String-valued keys take one of a fixed set of values. amdgpu-sched-strategy "max-occupancy" is LLVM's
    // own default strategy (no attribute is emitted).
    if(key == "amdgpu-sched-strategy")
    {
        static constexpr auto ALLOWED = std::to_array<const char*>({"max-occupancy",
                                                                    "max-ilp",
                                                                    "max-memory-clause",
                                                                    "iterative-ilp",
                                                                    "iterative-minreg",
                                                                    "iterative-maxocc"});
        for(const char* a : ALLOWED)
        {
            if(val == a)
            {
                return {};
            }
        }
        return "amdgpu-sched-strategy value '" + val
               + "' is not allowed (allowed: max-occupancy, max-ilp, max-memory-clause, "
                 "iterative-ilp, "
                 "iterative-minreg, "
                 "iterative-maxocc)";
    }
    if(key == "denormal-fp-math" || key == "denormal-fp-math-f32")
    {
        // "<output>" or "<output>,<input>", each one of LLVM's DenormalMode kinds.
        const auto kind = [](const std::string& k) {
            return k == "ieee" || k == "preserve-sign" || k == "positive-zero" || k == "dynamic";
        };
        const size_t comma = val.find(',');
        const bool ok = comma == std::string::npos
                            ? kind(val)
                            : kind(val.substr(0, comma)) && kind(val.substr(comma + 1));
        if(!ok)
        {
            std::string msg = key + " value '";
            msg += val;
            msg += "' must be <mode> or <mode>,<mode> with mode one of ieee, preserve-sign, "
                   "positive-zero, dynamic";
            return msg;
        }
        return {};
    }
    if(val == "true" || val == "false")
    {
        return {};
    }
    const auto notIntegerList = [&] {
        std::string msg = key + " value '";
        msg += val;
        msg += "' must be an integer, a comma-separated integer list, or true/false";
        return msg;
    };
    bool digit = false;
    for(size_t i = 0; i < val.size(); ++i)
    {
        const char c = val[i];
        if(c >= '0' && c <= '9')
        {
            digit = true;
        }
        else if(c != ',' || !digit || i + 1 == val.size())
        {
            return notIntegerList();
        }
        else
        {
            digit = false;
        }
        if(i > 40)
        {
            return key + " value is too long";
        }
    }
    if(!digit)
    {
        return notIntegerList();
    }
    // A register budget of 0 crashes LLVM's register allocator on gfx908; small budgets
    // fail cleanly ("ran out of registers").
    if((key == "amdgpu-num-vgpr" || key == "amdgpu-num-sgpr")
       && std::strtoll(val.c_str(), nullptr, 10) == 0)
    {
        return key + " value '" + val + "': a kernel needs registers (use 1 or more)";
    }
    return {};
}

// jitkc.fn_attr(key, value): adds an LLVM function attribute to the kernel, e.g.
// jitkc.fn_attr("amdgpu-waves-per-eu", "2,2") or jitkc.fn_attr("target-features", "+cumode").
// Only "amdgpu-*" keys, "target-features" and the denormal modes ("denormal-fp-math",
// "denormal-fp-math-f32", e.g. "preserve-sign,preserve-sign" for flush-to-zero) are accepted.
int bFnAttr(jkl_State* l)
{
    const std::string key = jklL_checkstring(l, 1);
    const std::string val = jklL_checkstring(l, 2);
    if(!key.starts_with("amdgpu-") && key != "target-features" && key != "denormal-fp-math"
       && key != "denormal-fp-math-f32")
    {
        return jklL_error(
            l,
            "fn_attr: key must start with 'amdgpu-' or be 'target-features', 'denormal-fp-math' or "
            "'denormal-fp-math-f32' (got '%s')",
            key.c_str());
    }
    if(const auto e = checkFnAttr(key, val); !e.empty())
    {
        return jklL_error(l, "fn_attr: %s", e.c_str());
    }
    currentBuilder(l).kernel().fnAttrs.emplace_back(key, val);
    return 0;
}

// jitkc.fast_math(flags, fn): runs fn with LLVM fast-math flags on every float op it builds.
// flags: "fast" (all), or a comma list of reassoc, nnan, ninf, nsz, arcp, contract, afn, nocontract.
// contract is on by default (DEFAULT_FMF) and in every scope; "nocontract" removes it, so the
// scope's multiplies and adds each round separately (error-free transforms, compensated sums).
// For ports whose original sets them (fastmath=fast reductions): the backend then
// reassociates exactly as it does for the original.
int bFastMath(jkl_State* l)
{
    const std::string spec = jklL_checkstring(l, 1);
    jklL_checktype(l, 2, JKL_TFUNCTION);
    uint8_t f = DEFAULT_FMF;
    bool fast = false;
    bool noContract = false;
    size_t pos = 0;
    while(pos <= spec.size())
    {
        const size_t c = spec.find(',', pos);
        const std::string t
            = spec.substr(pos, c == std::string::npos ? std::string::npos : c - pos);
        if(t == "fast")
        {
            f |= 127;
            fast = true;
        }
        else if(t == "reassoc")
        {
            f |= 1;
        }
        else if(t == "nnan")
        {
            f |= 2;
        }
        else if(t == "ninf")
        {
            f |= 4;
        }
        else if(t == "nsz")
        {
            f |= 8;
        }
        else if(t == "arcp")
        {
            f |= 16;
        }
        else if(t == "contract")
        {
            f |= 32;
        }
        else if(t == "afn")
        {
            f |= 64;
        }
        else if(t == "nocontract")
        {
            noContract = true;
        }
        else if(!t.empty())
        {
            return jklL_error(l, "fast_math: unknown flag '%s'", t.c_str());
        }
        if(c == std::string::npos)
        {
            break;
        }
        pos = c + 1;
    }
    if(noContract)
    {
        if(fast)
        {
            return jklL_error(l, "fast_math: 'fast' and 'nocontract' contradict");
        }
        f = static_cast<uint8_t>(f & ~FMF_CONTRACT);
    }
    const uint8_t saved = currentBuilder(l).fastMath();
    currentBuilder(l).setFastMath(f);
    jkl_pushvalue(l, 2);
    jkl_call(l, 0, JKL_MULTRET);
    currentBuilder(l).setFastMath(saved);
    return jkl_gettop(l) - 2;
}

// jitkc.ir_flags(flags, fn): runs fn with LLVM poison-generating flags on the ops it builds, like
// jitkc.fast_math for floats. flags: a comma list of nsw, nuw (integer add/sub/mul/shl) and inbounds
// (address arithmetic of p:at / p[i] / p:load / p:store), volatile, nontemporal, wrap, or "" for the
// default. Use them where the index arithmetic cannot wrap and the addresses stay in bounds: wrap flags
// let LLVM widen and strength-reduce loop indices, so they reach the ISA. Returns fn's results.
// The default nsw (DEFAULT_IR_FLAGS: i32 / i64 add, sub, mul, neg and a jitkc.for_ step, C's signed int) is
// on outside any scope and inside every one, as contract is for jitkc.fast_math. "wrap" removes it, so
// the scope's integer arithmetic wraps modulo 2^N (hashes, RNG, float bit patterns, magic-number division,
// biased constants); "nuw" without "nsw" removes it too (unsigned arithmetic).
int bIrFlags(jkl_State* l)
{
    const std::string spec = jklL_checkstring(l, 1);
    jklL_checktype(l, 2, JKL_TFUNCTION);
    uint8_t f = DEFAULT_IR_FLAGS;
    bool wrap = false;
    size_t pos = 0;
    while(pos <= spec.size())
    {
        const size_t c = spec.find(',', pos);
        const std::string t
            = spec.substr(pos, c == std::string::npos ? std::string::npos : c - pos);
        if(t == "nsw")
        {
            f |= 1;
        }
        else if(t == "nuw")
        {
            f |= 2;
        }
        else if(t == "inbounds")
        {
            f |= 4;
        }
        else if(t == "volatile")
        {
            f |= 8;
        }
        else if(t == "nontemporal")
        {
            f |= 16;
        }
        else if(t == "wrap")
        {
            wrap = true;
        }
        else if(!t.empty())
        {
            return jklL_error(
                l,
                "ir_flags: unknown flag '%s' (nsw, nuw, inbounds, volatile, nontemporal, wrap)",
                t.c_str());
        }
        if(c == std::string::npos)
        {
            break;
        }
        pos = c + 1;
    }
    if(wrap && (f & 3) != 0)
    {
        return jklL_error(l, "ir_flags: 'wrap' and '%s' contradict", (f & 1) != 0 ? "nsw" : "nuw");
    }
    if(wrap || (f & 3) == 2)
    {
        f = static_cast<uint8_t>(f & ~IRF_NSW_DEFAULT);
    }
    const uint8_t saved = currentBuilder(l).irFlags();
    currentBuilder(l).setIrFlags(f);
    jkl_pushvalue(l, 2);
    jkl_call(l, 0, JKL_MULTRET);
    currentBuilder(l).setIrFlags(saved);
    return jkl_gettop(l) - 2;
}

// jitkc.llvm_option(name, value): an LLVM backend option for this kernel's code generation, e.g.
// jitkc.llvm_option("enable-post-misched", "false") -- per-kernel backend options, as other DSLs set them.
// Applied (as -name=value) to this compile's backend only.
int bLlvmOption(jkl_State* l)
{
    const std::string name = jklL_checkstring(l, 1);
    const std::string val = jklL_checkstring(l, 2);
    // An explicit allow-list, not arbitrary -mllvm strings: LLVM's options are process-global and
    // an option can change any later stage of code generation (RFC 0023 A3).
    // Each row is an option a port needs and the values it may take.
    struct Allowed
    {
        const char* name;
        std::initializer_list<const char*> values;
    };
    // Aggregate-initialized in place, so each row's initializer_list array lives as long as the row.
    static const std::array<Allowed, 6> s_allowed = {{
        // Per-kernel backend options that DSL kernels set (attention prefill / decode, backward dQ / dK/dV).
        {.name = "enable-post-misched", .values = {"true", "false"}},
        {.name = "lsr-drop-solution", .values = {"true", "false"}},
        {.name = "amdgpu-use-amdgpu-trackers", .values = {"true", "false"}},
        // MFMAs in VGPR form, for kernels that allow zero AGPRs ("amdgpu-agpr-alloc"="0,0").
        {.name = "amdgpu-mfma-vgpr-form", .values = {"true", "false"}},
        // LLVM's AGPR handling for MFMA accumulators (the passes that rewrite VGPR-form MFMA chains whose results were
        // assigned AGPRs, and prepare AGPR allocation): to compare against std.mfma acc_file = "agpr".
        {.name = "amdgpu-rewrite-agpr-copy-mfma", .values = {"true", "false"}},
        {.name = "amdgpu-prepare-agpr-alloc", .values = {"true", "false"}},
    }};
    const Allowed* row = nullptr;
    for(const Allowed& a : s_allowed)
    {
        if(name == a.name)
        {
            row = &a;
        }
    }
    if(row == nullptr)
    {
        std::string names;
        for(const Allowed& a : s_allowed)
        {
            names += std::string(names.empty() ? "" : ", ") + a.name;
        }
        return jklL_error(l,
                          "llvm_option: '%s' is not an allowed option (allowed: %s)",
                          name.c_str(),
                          names.c_str());
    }
    bool okVal = false;
    for(const char* v : row->values)
    {
        okVal |= val == v;
    }
    if(!okVal)
    {
        return jklL_error(
            l, "llvm_option: value '%s' is not allowed for '%s'", val.c_str(), name.c_str());
    }
    currentBuilder(l).kernel().llvmOptions.push_back("-" + name + "=" + val);
    return 0;
}

// jitkc.symbol(name): the kernel's symbol for this knob vector, overriding the descriptor's entry
// (a family whose original names its kernels per variant, e.g. an f32 twin of a 16-bit kernel).
int bSymbol(jkl_State* l)
{
    const std::string name = jklL_checkstring(l, 1);
    if(name.empty())
    {
        return jklL_error(l, "symbol: empty name");
    }
    currentBuilder(l).kernel().name = name;
    return 0;
}

// jitkc.require(cond, msg): compile-time rejection of an unsupported knob combination.
int bRequire(jkl_State* l)
{
    if(jkl_toboolean(l, 1) == 0)
    {
        return jklL_error(l, "unsupported: %s", jklL_optstring(l, 2, "requirement failed"));
    }
    return 0;
}

// jitkc.import("std.wmma"): runs a module (once per compile) and returns the table it returns. The
// compiler resolved and read every literally named module before the kernel ran
// (core/modules.h); this only runs that snapshot, so kernels never touch files. A module sees
// the base library, `jitkc`, `target` and print, but not params or knobs: it gets what it needs as
// arguments. Its globals are private to it.
int bImport(jkl_State* l)
{
    std::string name = jklL_checkstring(l, 1);
    if(name == "std")
    { // the library's own table: std/version.lua (VERSION, MAJOR, pin, at_least)
        name = "std.version";
    }
    FrontGen* g = gen(l);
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
    if(!validModuleName(name))
    {
        return jklL_error(
            l,
            "jitkc.import: '%s' is not a module name (dotted identifiers, e.g. \"std.wmma\")",
            name.c_str());
    }
    const ModuleSet* ms = g->gc->modules;
    if(ms != nullptr)
    {
        if(const auto it = ms->missing.find(name); it != ms->missing.end())
        {
            return jklL_error(l,
                              "jitkc.import: module '%s' not found (searched: %s)",
                              name.c_str(),
                              it->second.c_str());
        }
    }
    const Module* mp = nullptr;
    if(ms != nullptr)
    {
        if(const auto it = ms->found.find(name); it != ms->found.end())
        {
            mp = &it->second;
        }
    }
    if(mp == nullptr)
    {
        return jklL_error(
            l,
            "jitkc.import: module '%s' was not named by a string literal: write "
            "jitkc.import(\"%s\") "
            "(the "
            "compiler finds imports before the kernel runs, to put their text in the cache key)",
            name.c_str(),
            name.c_str());
    }
    const Module& m = *mp;
    const std::string chunk = "@" + m.chunk;
    if(jklL_loadbuffer(l, m.text.data(), m.text.size(), chunk.c_str()) != JKL_OK)
    {
        return jklL_error(l, "jitkc.import: %s", jkl_tostring(l, -1));
    }
    // _ENV of the module: a private table that falls back to the module base environment.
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
                          m.chunk.c_str(),
                          jklL_typename(l, -1));
    }
    jkl_pushvalue(l, -1);
    jkl_setfield(l, cache, name.c_str());
    return 1;
}

// jitkc.llvm_version() -> major, minor, patch of the LLVM that compiles the kernel. For choosing
// between intrinsic spellings that changed across LLVM releases (std.wmma does).
int bLlvmVersion(jkl_State* l)
{
    const std::array<int, 3>& v = gen(l)->gc->llvmVersion;
    jkl_pushinteger(l, v[0]);
    jkl_pushinteger(l, v[1]);
    jkl_pushinteger(l, v[2]);
    return 3;
}

// ---- language features std builds on

const char* kFuncMT = "jitkc.Func";

// Calls device function `fi` with the jkl arguments from index `first` on; pushes its results.
int callFunc(jkl_State* l, int fi, int first)
{
    const Function& fn = *currentBuilder(l).kernel().funcs[fi];
    std::vector<Value*> args;
    const int top = jkl_gettop(l);
    for(int i = first; i <= top; ++i)
    {
        const auto pi = static_cast<size_t>(i - first);
        args.push_back(toValue(l, i, pi < fn.params.size() ? &fn.params[pi]->type : nullptr));
    }
    const std::vector<Value*> rs = currentBuilder(l).call(fi, args);
    checkBuilder(l);
    jklL_checkstack(l, static_cast<int>(rs.size()), "call: too many results");
    for(Value* r : rs)
    {
        pushValue(l, r);
    }
    return static_cast<int>(rs.size());
}
int funcCall(jkl_State* l) // f(args...)
{
    const int fi = *static_cast<int*>(jklL_checkudata(l, 1, kFuncMT));
    return callFunc(l, fi, 2);
}
int funcTostring(jkl_State* l)
{
    const int fi = *static_cast<int*>(jklL_checkudata(l, 1, kFuncMT));
    jkl_pushfstring(l, "<device function %s>", currentBuilder(l).kernel().funcs[fi]->name.c_str());
    return 1;
}

// jitkc.func{name = "step", params = {"vec<f32,16>", "f32"}, results = {"vec<f32,16>"}, inline = false,
//          body = function(acc, x) ... return acc2 end} -> f; call it as f(acc, x) or jitkc.call(f, acc, x).
// The body runs once, now, building one internal LLVM function (noinline unless inline = true), so a
// large block used many times is emitted once (op cap, compile time). Inside the body only the
// parameters, constants and LDS arrays are visible: kernel params and kernel values are passed in.
int bFunc(jkl_State* l)
{
    jklL_checktype(l, 1, JKL_TTABLE);
    jkl_pushnil(l);
    while(jkl_next(l, 1) != 0)
    {
        static constexpr auto KEYS
            = std::to_array<const char*>({"name", "params", "results", "inline", "body"});
        bool known = false;
        if(jkl_type(l, -2) == JKL_TSTRING)
        {
            for(const char* k : KEYS)
            {
                known |= std::strcmp(jkl_tostring(l, -2), k) == 0;
            }
        }
        if(!known)
        {
            return jklL_error(
                l,
                "jitkc.func: unknown option '%s' (name, params, results, inline, body)",
                jkl_type(l, -2) == JKL_TSTRING ? jkl_tostring(l, -2) : "?");
        }
        jkl_pop(l, 1);
    }
    jkl_getfield(l, 1, "name");
    const std::string name = jklL_checkstring(l, -1);
    jkl_pop(l, 1);
    const auto types = [&](const char* key) {
        std::vector<Type> ts;
        jkl_getfield(l, 1, key);
        if(!jkl_isnil(l, -1))
        {
            jklL_checktype(l, -1, JKL_TTABLE);
            for(jkl_Integer i = 1; i <= jklL_len(l, -1); ++i)
            {
                jkl_geti(l, -1, i);
                ts.push_back(parseTypeArg(l, -1));
                jkl_pop(l, 1);
            }
        }
        jkl_pop(l, 1);
        return ts;
    };
    const std::vector<Type> params = types("params");
    std::vector<Type> results = types("results");
    jkl_getfield(l, 1, "inline");
    const bool alwaysInline = jkl_toboolean(l, -1) != 0;
    jkl_pop(l, 1);
    jkl_getfield(l, 1, "body");
    jklL_checktype(l, -1, JKL_TFUNCTION);
    const int body = jkl_gettop(l);
    const std::vector<Value*> ps = currentBuilder(l).beginFunc(name, params, results, alwaysInline);
    checkBuilder(l);
    const int top = jkl_gettop(l);
    jklL_checkstack(l, static_cast<int>(ps.size()) + 2, "jitkc.func: too many parameters");
    jkl_pushvalue(l, body);
    for(Value* v : ps)
    {
        pushValue(l, v);
    }
    jkl_call(l, static_cast<int>(ps.size()), JKL_MULTRET);
    std::vector<Value*> rs;
    for(int i = top + 1; i <= jkl_gettop(l); ++i)
    {
        const auto ri = static_cast<size_t>(i - top - 1);
        Value* v = toValueOrNull(l, i);
        if((v == nullptr) && (jkl_isnumber(l, i) != 0) && ri < results.size())
        {
            v = toValue(l, i, &results[ri]);
        }
        if(v == nullptr)
        {
            return jklL_error(l,
                              "jitkc.func '%s': return value #%d is a %s, not a device value",
                              name.c_str(),
                              static_cast<int>(ri + 1),
                              jklL_typename(l, i));
        }
        rs.push_back(v);
    }
    jkl_settop(l, top);
    const int fi = currentBuilder(l).endFunc(rs);
    if(!currentBuilder(l).ok())
    {
        jkl_Debug ar;
        jkl_pushvalue(l, body);
        jkl_getinfo(l, ">S", &ar);
        return jklL_error(l,
                          "%s (function body: %s:%d-%d)",
                          currentBuilder(l).error().c_str(),
                          ar.short_src,
                          ar.linedefined,
                          ar.lastlinedefined);
    }
    *static_cast<int*>(jkl_newuserdatauv(l, sizeof(int), 0)) = fi;
    jklL_setmetatable(l, kFuncMT);
    return 1;
}

// jitkc.call(f, args...): call a jitkc.func handle (the same as f(args...)).
int bCallAny(jkl_State* l)
{
    if(int* fi = static_cast<int*>(jklL_testudata(l, 1, kFuncMT)))
    {
        return callFunc(l, *fi, 2);
    }
    return jklL_error(
        l,
        "jitkc.call: the first argument must be a jitkc.func handle, got a %s (kernels "
        "contain no LLVM IR text)",
        jklL_typename(l, 1));
}

// jitkc.has(feature) -> boolean: whether this compiler has a language feature, so std chooses a path at
// compile time. Unknown names are false (a newer std can probe features an older
// compiler lacks).
int bHas(jkl_State* l)
{
    static constexpr auto FEATURES = std::to_array<const char*>(
        {"iter_args",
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
         "asm_multi",
         // device while_ loops, break_ and continue_
         "while",
         "break",
         "continue"});
    const std::string f = jklL_checkstring(l, 1);
    bool on = false;
    for(const char* x : FEATURES)
    {
        on |= f == x;
    }
    jkl_pushboolean(l, static_cast<int>(on));
    return 1;
}

// jitkc.uniform(v): v's value in the wave's first active lane (llvm.amdgcn.readfirstlane), so LLVM keeps it
// (and what is built from it, e.g. a buffer resource from a device-side table entry) in SGPRs. The
// kernel promises v is wave-uniform; if it is not, every lane gets the first lane's value.
int bUniform(jkl_State* l)
{
    Value* v = checkValue(l, 1, "jitkc.uniform");
    const Type& t = v->type;
    std::string suffix;
    if(t.isScalar() && t.scalar != Scalar::I1)
    {
        suffix = std::string(".") + scalarName(t.scalar);
    }
    else if(t.isPointer() && t.lanes == 1)
    {
        suffix = ".p" + std::to_string(static_cast<int>(t.space));
    }
    else
    {
        return jklL_error(
            l, "jitkc.uniform: expects a scalar (not i1) or a pointer, got %s", t.str().c_str());
    }
    Value* r = currentBuilder(l).intrinsic("llvm.amdgcn.readfirstlane" + suffix, t, {v});
    checkBuilder(l);
    pushValue(l, r);
    return 1;
}

// jitkc.assume(cond): llvm.assume(cond) -- a fact the optimizer may use (a false one is undefined behavior).
int bAssume(jkl_State* l)
{
    Value* c = toValue(l, 1, nullptr);
    if(c->type != Type::scalarTy(Scalar::I1))
    {
        return jklL_error(
            l, "jitkc.assume: expects an i1 condition, got %s", c->type.str().c_str());
    }
    currentBuilder(l).intrinsic("llvm.assume", Type::voidTy(), {c});
    checkBuilder(l);
    return 0;
}

// jitkc.num_groups(d) -> i32: the number of workgroups of the dispatch in dimension d, from the hidden kernel
// argument hidden_block_count_{x,y,z} (code object v5+: implicit argument offsets 0, 4, 8), which the
// runtime fills; no division of the dispatch packet's grid size. Range [1, 2^31 - 1].
int bNumGroups(jkl_State* l)
{
    const int d = static_cast<int>(intArg(l, 1, 0, 2, "num_groups: dim", 0));
    Builder& b = currentBuilder(l);
    const Type i32 = Type::scalarTy(Scalar::I32);
    Value* p = b.intrinsic(
        "llvm.amdgcn.implicitarg.ptr", Type::pointerTy(Scalar::I32, Space::CONSTANT), {});
    Value* at = b.ptrAdd(p, b.constInt(i32, d));
    MemAttrs m;
    m.md = MD_INVARIANT_LOAD;
    Value* r = b.load(at, i32, 4, m);
    checkBuilder(l);
    Op* op = b.kernel().ops.back().get();
    op->hasRange = true;
    op->rangeLo = 1;
    op->rangeHi = 0x7fffffff;
    pushValue(l, r);
    return 1;
}

// JSON text of a jkl value for jitkc.note: a sequence becomes an array, a table with string keys an object
// (keys sorted), numbers / booleans / strings as themselves. Deterministic.
nlohmann::json noteJson(jkl_State* l, int idx, int depth)
{
    idx = jkl_absindex(l, idx);
    if(depth > 32)
    {
        jklL_error(l, "jitkc.note: value nests deeper than 32 levels");
    }
    switch(jkl_type(l, idx))
    {
    case JKL_TBOOLEAN:
        return static_cast<bool>(jkl_toboolean(l, idx));
    case JKL_TSTRING:
        return std::string(jkl_tostring(l, idx));
    case JKL_TNUMBER:
        if(jkl_isinteger(l, idx) != 0)
        {
            return static_cast<int64_t>(jkl_tointeger(l, idx));
        }
        if(!std::isfinite(jkl_tonumber(l, idx)))
        {
            jklL_error(l, "jitkc.note: numbers must be finite");
        }
        return jkl_tonumber(l, idx);
    case JKL_TTABLE:
    {
        const jkl_Integer n = jklL_len(l, idx);
        size_t count = 0;
        bool strKeys = true;
        jkl_pushnil(l);
        while(jkl_next(l, idx) != 0)
        {
            ++count;
            strKeys &= jkl_type(l, -2) == JKL_TSTRING;
            jkl_pop(l, 1);
        }
        if(std::cmp_equal(count, n))
        {
            nlohmann::json a = nlohmann::json::array();
            for(jkl_Integer i = 1; i <= n; ++i)
            {
                jkl_geti(l, idx, i);
                a.push_back(noteJson(l, -1, depth + 1));
                jkl_pop(l, 1);
            }
            return a;
        }
        if(!strKeys)
        {
            jklL_error(
                l,
                "jitkc.note: a table must be a sequence (array) or have only string keys (object)");
        }
        nlohmann::json o = nlohmann::json::object();
        jkl_pushnil(l);
        while(jkl_next(l, idx) != 0)
        {
            o[jkl_tostring(l, -2)] = noteJson(l, -1, depth + 1);
            jkl_pop(l, 1);
        }
        return o;
    }
    default:
        jklL_error(l, "jitkc.note: cannot write a %s value", jklL_typename(l, idx));
    }
    return {};
}

// jitkc.note(key, value): an artifact note, written to the artifact metadata's "notes" object under key.
// value is a JSON text (string) or a jkl value (table / number / boolean). The compiler never reads notes;
// std publishes layouts and lane maps there for visualization tools. One note per key; 1 MiB in total.
int bNote(jkl_State* l)
{
    const std::string key = jklL_checkstring(l, 1);
    bool okKey = !key.empty() && key.size() <= 128;
    for(const char c : key)
    {
        okKey &= (std::isalnum(static_cast<unsigned char>(c)) != 0) || c == '_' || c == '.'
                 || c == '-' || c == ':' || c == '/';
    }
    if(!okKey)
    {
        return jklL_error(
            l,
            "jitkc.note: key '%s' must be 1-128 characters of letters, digits and _ . - : /",
            key.c_str());
    }
    GenContext* gc = gen(l)->gc;
    if(gc->notes.contains(key))
    {
        return jklL_error(l, "jitkc.note: the artifact already has a note '%s'", key.c_str());
    }
    std::string text;
    if(jkl_type(l, 2) == JKL_TSTRING)
    {
        const nlohmann::json j = nlohmann::json::parse(jkl_tostring(l, 2), nullptr, false);
        if(j.is_discarded())
        {
            return jklL_error(l, "jitkc.note '%s': the string is not valid JSON", key.c_str());
        }
        text = j.dump();
    }
    else
    {
        text = noteJson(l, 2, 0).dump();
    }
    constexpr size_t MAX_NOTE_BYTES = size_t(1) << 20;
    if(gc->noteBytes + text.size() + key.size() > MAX_NOTE_BYTES)
    {
        return jklL_error(l, "jitkc.note '%s': notes exceed 1 MiB per artifact", key.c_str());
    }
    gc->noteBytes += text.size() + key.size();
    gc->notes[key] = std::move(text);
    return 0;
}

// Scheduling-group mask by name (llvm.amdgcn.sched.group.barrier / sched.barrier masks) or number.
int64_t schedMask(jkl_State* l, int idx)
{
    if(jkl_isinteger(l, idx) != 0)
    {
        return intArg(l, idx, 0, 0x7ff, "schedule: mask");
    }
    static constexpr auto MASKS = std::to_array<std::pair<const char*, int64_t>>({
        {"none", 0},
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
        {"trans", 1024},
    });
    const char* n = jklL_checkstring(l, idx);
    for(const auto& [name, m] : MASKS)
    {
        if(std::strcmp(n, name) == 0)
        {
            return m;
        }
    }
    jklL_error(l,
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
int bSchedule(jkl_State* l)
{
    jklL_checktype(l, 1, JKL_TTABLE);
    jklL_checktype(l, 2, JKL_TFUNCTION);
    std::vector<std::pair<int64_t, int64_t>> groups;
    for(jkl_Integer i = 1; i <= jklL_len(l, 1); ++i)
    {
        jkl_geti(l, 1, i);
        if(!jkl_istable(l, -1))
        {
            return jklL_error(
                l, "jitkc.schedule: pattern entry #%d must be {group, count}", static_cast<int>(i));
        }
        jkl_geti(l, -1, 1);
        const int64_t mask = schedMask(l, -1);
        jkl_geti(l, -2, 2);
        const int64_t n = intArg(l, -1, 1, 1024, "schedule: count");
        jkl_pop(l, 3);
        groups.emplace_back(mask, n);
    }
    if(groups.empty())
    {
        return jklL_error(l, "jitkc.schedule: empty pattern");
    }
    int64_t reps = 1;
    int64_t sync = -1;
    bool fence = false;
    if(!jkl_isnoneornil(l, 3))
    {
        jklL_checktype(l, 3, JKL_TTABLE);
        jkl_pushnil(l);
        while(jkl_next(l, 3) != 0)
        {
            const char* k = jkl_type(l, -2) == JKL_TSTRING ? jkl_tostring(l, -2) : "?";
            if(std::strcmp(k, "reps") == 0)
            {
                reps = intArg(l, -1, 1, 4096, "schedule: reps");
            }
            else if(std::strcmp(k, "sync") == 0)
            {
                sync = intArg(l, -1, 0, 1 << 20, "schedule: sync");
            }
            else if(std::strcmp(k, "fence") == 0)
            {
                fence = (jkl_toboolean(l, -1) != 0);
            }
            else
            {
                return jklL_error(l, "jitkc.schedule: unknown option '%s' (reps, sync, fence)", k);
            }
            jkl_pop(l, 1);
        }
    }
    Builder& b = currentBuilder(l);
    const Type i32 = Type::scalarTy(Scalar::I32);
    const size_t mark = b.regionMark();
    if(fence)
    {
        b.intrinsic("llvm.amdgcn.sched.barrier", Type::voidTy(), {b.constInt(i32, 0)});
    }
    jkl_settop(l, 2);
    jkl_call(l, 0, JKL_MULTRET);
    checkBuilder(l);
    if(!b.straightLineSince(mark))
    {
        return jklL_error(
            l,
            "jitkc.schedule: the region contains a device if / loop / ret; a schedule region must "
            "be "
            "straight-line "
            "code (one basic block): put the jitkc.schedule call inside the loop body instead");
    }
    if(sync < 0)
    {
        sync = b.kernel().nextSyncId++;
    }
    for(int64_t r = 0; r < reps; ++r)
    {
        for(const auto& [mask, n] : groups)
        {
            b.intrinsic("llvm.amdgcn.sched.group.barrier",
                        Type::voidTy(),
                        {b.constInt(i32, mask), b.constInt(i32, n), b.constInt(i32, sync)});
        }
    }
    if(fence)
    {
        b.intrinsic("llvm.amdgcn.sched.barrier", Type::voidTy(), {b.constInt(i32, 0)});
    }
    checkBuilder(l);
    return jkl_gettop(l) - 1; // fn's results (index 1 is the pattern)
}

// jitkc.setprio(n): s_setprio n (0..3), the wave's issue priority (ping-pong: the wave group in its MMA
// stage raises it).
int bSetprio(jkl_State* l)
{
    const int64_t n = intArg(l, 1, 0, 3, "setprio");
    currentBuilder(l).intrinsic("llvm.amdgcn.s.setprio",
                                Type::voidTy(),
                                {currentBuilder(l).constInt(Type::scalarTy(Scalar::I16), n)});
    checkBuilder(l);
    return 0;
}

void registerAll(jkl_State* l)
{
    jklL_newmetatable(l, kValueMT);
    const auto meta = std::to_array<jklL_Reg>({{.name = "__add", .func = lAdd},
                                               {.name = "__sub", .func = lSub},
                                               {.name = "__mul", .func = lMul},
                                               {.name = "__div", .func = lDiv},
                                               {.name = "__mod", .func = lMod},
                                               {.name = "__idiv", .func = lIdiv},
                                               {.name = "__unm", .func = lUnm},
                                               {.name = "__band", .func = lBand},
                                               {.name = "__bor", .func = lBor},
                                               {.name = "__bxor", .func = lBxor},
                                               {.name = "__shl", .func = lShl},
                                               {.name = "__shr", .func = lShr},
                                               {.name = "__eq", .func = lEqMeta},
                                               {.name = "__lt", .func = lLtMeta},
                                               {.name = "__le", .func = lLeMeta},
                                               {.name = "__index", .func = lValueIndex},
                                               {.name = "__newindex", .func = lValueNewindex},
                                               {.name = "__tostring", .func = lValueTostring},
                                               {.name = nullptr, .func = nullptr}});
    jklL_setfuncs(l, meta.data(), 0);
    jkl_newtable(l);
    const auto methods = std::to_array<jklL_Reg>(
        {{.name = "type", .func = mType},     {.name = "cast", .func = mCast},
         {.name = "ucast", .func = mUcast},   {.name = "bitcast", .func = mBitcast},
         {.name = "trunc", .func = mTrunc},   {.name = "at", .func = mAt},
         {.name = "gep", .func = mGep},       {.name = "load", .func = mLoad},
         {.name = "store", .func = mStore},   {.name = "extract", .func = mExtract},
         {.name = "insert", .func = mInsert}, {.name = "lt", .func = lLt},
         {.name = "le", .func = lLe},         {.name = "gt", .func = lGt},
         {.name = "ge", .func = lGe},         {.name = "eq", .func = lEq},
         {.name = "ne", .func = lNe},         {.name = "ult", .func = lUlt},
         {.name = "ule", .func = lUle},       {.name = "ugt", .func = lUgt},
         {.name = "uge", .func = lUge},       {.name = nullptr, .func = nullptr}});
    jklL_setfuncs(l, methods.data(), 0);
    jkl_setfield(l, -2, "methods");
    jkl_pop(l, 1);

    jklL_newmetatable(l, kAliasMT); // alias domain / scope handles (opaque)
    jkl_pop(l, 1);

    jklL_newmetatable(l, kFuncMT); // jitkc.func handles: callable
    jkl_pushcfunction(l, funcCall);
    jkl_setfield(l, -2, "__call");
    jkl_pushcfunction(l, funcTostring);
    jkl_setfield(l, -2, "__tostring");
    jkl_pop(l, 1);

    jklL_newmetatable(l, kVarMT);
    jkl_newtable(l);
    const auto vm = std::to_array<jklL_Reg>({{.name = "get", .func = vGet},
                                             {.name = "set", .func = vSet},
                                             {.name = nullptr, .func = nullptr}});
    jklL_setfuncs(l, vm.data(), 0);
    jkl_setfield(l, -2, "__index");
    jkl_pop(l, 1);

    jkl_newtable(l);
    const auto fns = std::to_array<jklL_Reg>(
        {{.name = "const", .func = bConst},
         {.name = "thread_id", .func = bThreadId},
         {.name = "block_id", .func = bBlockId},
         {.name = "block_size", .func = bBlockSize},
         {.name = "let", .func = bLet},
         {.name = "global_id", .func = bGlobalId},
         {.name = "sqrt", .func = bSqrt},
         {.name = "rsqrt", .func = bRsqrt},
         {.name = "exp", .func = bExp},
         {.name = "exp2", .func = bExp2},
         {.name = "log", .func = bLog},
         {.name = "log2", .func = bLog2},
         {.name = "abs", .func = bAbs},
         {.name = "floor", .func = bFloor},
         {.name = "ceil", .func = bCeil},
         {.name = "min", .func = bMin},
         {.name = "max", .func = bMax},
         {.name = "fma", .func = bFma},
         {.name = "select", .func = bSelect},
         {.name = "cast", .func = bCast},
         {.name = "bitcast", .func = bBitcast},
         {.name = "splat", .func = bSplat},
         {.name = "vec", .func = bVec},
         {.name = "barrier", .func = bBarrier},
         {.name = "ret", .func = bRet},
         {.name = "lds", .func = bLds},
         {.name = "atomic_add", .func = bAtomicAdd},
         {.name = "atomic", .func = bAtomic},
         {.name = "atomic_cas", .func = bAtomicCas},
         {.name = "fence", .func = bFence},
         {.name = "repeat_until", .func = bRepeatUntil},
         {.name = "wait", .func = bWait},
         {.name = "asm", .func = bAsm},
         {.name = "param_facts", .func = bParamFacts},
         {.name = "umin", .func = bUmin},
         {.name = "umax", .func = bUmax},
         {.name = "shuffle", .func = bShuffle},
         {.name = "concat", .func = bConcat},
         {.name = "fcmp", .func = bFcmp},
         {.name = "alias_domain", .func = bAliasDomain},
         {.name = "alias_scope", .func = bAliasScope},
         {.name = "alias", .func = bAlias},
         {.name = "intrinsic", .func = bIntrinsic},
         {.name = "if_", .func = bIf},
         {.name = "for_", .func = bFor},
         {.name = "while_", .func = bWhile},
         {.name = "break_", .func = bBreak},
         {.name = "continue_", .func = bContinue},
         {.name = "var", .func = bVar},
         {.name = "require", .func = bRequire},
         {.name = "fn_attr", .func = bFnAttr},
         {.name = "buffer", .func = bBuffer},
         {.name = "autovectorize", .func = bAutovectorize},
         {.name = "block_order", .func = bBlockOrder},
         {.name = "flat_workgroup_min", .func = bFlatWorkgroupMin},
         {.name = "ir_flags", .func = bIrFlags},
         {.name = "call", .func = bCallAny},
         {.name = "opaque", .func = bOpaque},
         {.name = "fast_math", .func = bFastMath},
         {.name = "symbol", .func = bSymbol},
         {.name = "llvm_option", .func = bLlvmOption},
         {.name = "prologue", .func = hookCall},
         {.name = "epilogue", .func = hookEpilogue},
         {.name = "and_", .func = bAnd},
         {.name = "or_", .func = bOr},
         {.name = "not_", .func = bNot},
         {.name = "lt", .func = lLt},
         {.name = "le", .func = lLe},
         {.name = "gt", .func = lGt},
         {.name = "ge", .func = lGe},
         {.name = "eq", .func = lEq},
         {.name = "ne", .func = lNe},
         {.name = "ult", .func = lUlt},
         {.name = "ule", .func = lUle},
         {.name = "ugt", .func = lUgt},
         {.name = "uge", .func = lUge},
         {.name = "udiv", .func = bUdiv},
         {.name = "urem", .func = bUrem},
         {.name = "ushr", .func = bUshr},
         {.name = "import", .func = bImport},
         {.name = "llvm_version", .func = bLlvmVersion},
         // device functions, features, hints, notes, hooks, schedule regions
         {.name = "func", .func = bFunc},
         {.name = "has", .func = bHas},
         {.name = "uniform", .func = bUniform},
         {.name = "assume", .func = bAssume},
         {.name = "num_groups", .func = bNumGroups},
         {.name = "note", .func = bNote},
         {.name = "hooks", .func = bHooks},
         {.name = "schedule", .func = bSchedule},
         {.name = "setprio", .func = bSetprio},
         {.name = nullptr, .func = nullptr}});
    jklL_setfuncs(l, fns.data(), 0);
    jkl_setglobal(l, "jitkc");
}

void pushVal(jkl_State* l, const desc::Val& v)
{
    if(auto* i = std::get_if<int64_t>(&v))
    {
        jkl_pushinteger(l, *i);
    }
    else if(auto* b = std::get_if<bool>(&v))
    {
        jkl_pushboolean(l, static_cast<int>(*b));
    }
    else
    {
        jkl_pushstring(l, std::get<std::string>(v).c_str());
    }
}

// print(...) in kernel code: jitkc's stdout is JSON, so debug output goes to stderr, prefixed
// with the kernel line ("[vector_add.jitkc:12] ..."). Arguments are tab-separated like jkl's print.
int lPrint(jkl_State* l)
{
    std::string line = "[" + kernelLocation(l) + "]";
    const int n = jkl_gettop(l);
    for(int i = 1; i <= n; ++i)
    {
        line += i == 1 ? " " : "\t";
        line += jklL_tolstring(l, i, nullptr);
        jkl_pop(l, 1);
    }
    std::fprintf(stderr, "%s\n", line.c_str());
    return 0;
}

// Compile-time budget for kernel code (RFC 0023 A3/A8: a bounded worst case, never a hang or
// an out-of-memory host). Counted, not timed, so whether a kernel fits is deterministic (A5).
constexpr size_t JKL_MEMORY_CAP = size_t(256) << 20; // bytes the jkl state may hold
constexpr uint64_t JKL_STEP_CAP
    = 50'000'000; // jkl operations (shipped kernels use a few million at most)
constexpr int JKL_HOOK_EVERY = 1000;

struct StepBudget
{
    size_t used = 0;
    uint64_t steps = 0;
    bool memoryHit = false;
};

void* budgetAlloc(void* ud, void* ptr, size_t osize, size_t nsize)
{
    auto* b = static_cast<StepBudget*>(ud);
    const size_t old
        = (ptr != nullptr) ? osize : 0; // for a new block osize is a type tag, not a size
    if(nsize == 0)
    {
        std::free(ptr);
        b->used -= old;
        return nullptr;
    }
    if(nsize > old && b->used - old + nsize > JKL_MEMORY_CAP)
    {
        b->memoryHit = true;
        return nullptr; // jkl raises JKL_ERRMEM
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
    auto* b = static_cast<StepBudget*>(ud);
    b->steps += JKL_HOOK_EVERY;
    if(b->steps > JKL_STEP_CAP)
    {
        jklL_error(l,
                   "compile-time budget exceeded: kernel code ran more than %d million operations "
                   "(an endless or very long loop? device loops are jitkc.for_)",
                   static_cast<int>(JKL_STEP_CAP / 1000000));
    }
}

// jkl patterns backtrack exponentially and run inside one C call, out of the instruction hook's
// reach, so string.find/match/gmatch/gsub are not part of the kernel language.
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
    jklL_traceback(l, l, (msg != nullptr) ? msg : fallback.c_str(), 1);
    return 1;
}

} // namespace

Generator jklGenerator(const desc::KernelFile& kf, const std::string& chunkName)
{
    const std::string code = kf.code;
    const int firstLine = kf.codeFirstLine;
    return [code, firstLine, chunkName](GenContext& gc) -> std::string {
        StepBudget budget;
        jkl_State* l = jkl_newstate(budgetAlloc, &budget);
        if(!l)
        {
            return "jkl: out of memory";
        }
        jkl_sethook(l, budgetHook, JKL_MASKCOUNT, JKL_HOOK_EVERY);
        // Sandbox: no io, os, package, debug; no file loading.
        jklL_requiref(l, JKL_GNAME, jklopen_base, 1);
        jklL_requiref(l, JKL_TABLIBNAME, jklopen_table, 1);
        jklL_requiref(l, JKL_STRLIBNAME, jklopen_string, 1);
        jklL_requiref(l, JKL_MATHLIBNAME, jklopen_math, 1);
        jkl_pop(l, 4);
        for(const char* g : {"dofile", "loadfile", "load", "require", "collectgarbage"})
        {
            jkl_pushnil(l);
            jkl_setglobal(l, g);
        }
        jkl_getglobal(l, "string");
        for(const char* f : {"find", "match", "gmatch", "gsub"})
        {
            jkl_pushcfunction(l, lNoPatterns);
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

        FrontGen g{.gc = &gc, .error = {}, .kernelChunk = chunkName, .importing = {}};
        jkl_pushlightuserdata(l, &g);
        jkl_setfield(l, JKL_REGISTRYINDEX, "jitkc.gen");
        registerAll(l);
        // Every op and value built from here on records the kernel line that built it.
        gc.b.setLocationProvider([l] { return kernelLocation(l); });

        // Params are globals; knobs and target facts are read-only tables.
        for(auto& [name, v] : gc.params)
        {
            pushValue(l, v);
            jkl_setglobal(l, name.c_str());
        }
        jkl_newtable(l);
        for(auto& [name, v] : gc.knobs)
        {
            pushVal(l, v);
            jkl_setfield(l, -2, name.c_str());
        }
        jkl_setglobal(l, "knob");
        jkl_newtable(l);
        for(const char* f : {"name",
                             "wave_size",
                             "lds_bytes",
                             "is_rdna",
                             "is_cdna",
                             "has_wmma",
                             "has_mfma",
                             "gfx_major",
                             "buffer_rsrc_word3",
                             "wmma_layout",
                             "vgpr_file",
                             "vgpr_granule",
                             "max_waves",
                             "agpr",
                             "sgpr_full_occupancy",
                             "has_packed_fp32"})
        {
            if(auto v = desc::targetFact(gc.target, f))
            {
                pushVal(l, *v);
                jkl_setfield(l, -2, f);
            }
        }
        jkl_setglobal(l, "target");

        // Imported modules: a cache by name, and the base environment modules see (a copy of the
        // globals so far, i.e. without params and knobs).
        jkl_newtable(l);
        jkl_setfield(l, JKL_REGISTRYINDEX, "jitkc.modules");
        jkl_newtable(l);
        jkl_pushglobaltable(l);
        jkl_pushnil(l);
        while(jkl_next(l, -2) != 0)
        {
            const bool skip = jkl_type(l, -2) == JKL_TSTRING
                              && (gc.params.contains(jkl_tostring(l, -2))
                                  || std::string(jkl_tostring(l, -2)) == "knob"
                                  || std::string(jkl_tostring(l, -2)) == "_G");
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

        // Pad with newlines so jkl line numbers match the kernel file.
        std::string padded(static_cast<size_t>(std::max(0, firstLine - 1)), '\n');
        padded += code;
        const std::string chunk = "@" + chunkName;
        std::string err;
        jkl_pushcfunction(l, traceback);
        // The error object may be any jkl value (error({}), error(nil)) or, after a foreign C++
        // exception, whatever is on the stack: never assume a string.
        const auto errText = [&] {
            if(budget.memoryHit)
            {
                return "compile-time memory budget exceeded: kernel code allocated more than "
                       + std::to_string(JKL_MEMORY_CAP >> 20) + " MB of kernel-code memory";
            }
            const char* m = jkl_type(l, -1) == JKL_TSTRING || jkl_type(l, -1) == JKL_TNUMBER
                                ? jkl_tostring(l, -1)
                                : nullptr;
            return std::string(m ? m : "error object is not a string");
        };
        if(jklL_loadbuffer(l, padded.data(), padded.size(), chunk.c_str()) != JKL_OK)
        {
            err = "jkl: " + errText();
        }
        else if(jkl_pcall(l, 0, 0, -2) != JKL_OK)
        {
            err = "kernel code: " + errText();
        }
        gc.b.setLocationProvider(nullptr);
        jkl_close(l);
        return err;
    };
}

} // namespace jitkc
