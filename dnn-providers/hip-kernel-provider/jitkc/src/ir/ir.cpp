// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "ir/ir.h"

#include <cctype>
#include <cstring>
#include <sstream>
#include <unordered_map>

namespace jitkc::ir
{

uint32_t scalarBits(Scalar s)
{
    switch(s)
    {
    case Scalar::I1:
        return 1;
    case Scalar::I8:
        return 8;
    case Scalar::I16:
    case Scalar::F16:
    case Scalar::BF16:
        return 16;
    case Scalar::I32:
    case Scalar::F32:
        return 32;
    case Scalar::I64:
    case Scalar::F64:
        return 64;
    }
    return 0;
}

const char* scalarName(Scalar s)
{
    switch(s)
    {
    case Scalar::I1:
        return "i1";
    case Scalar::I8:
        return "i8";
    case Scalar::I16:
        return "i16";
    case Scalar::I32:
        return "i32";
    case Scalar::I64:
        return "i64";
    case Scalar::F16:
        return "f16";
    case Scalar::BF16:
        return "bf16";
    case Scalar::F32:
        return "f32";
    case Scalar::F64:
        return "f64";
    }
    return "?";
}

std::optional<Scalar> parseScalar(const std::string& s)
{
    static const std::unordered_map<std::string, Scalar> m = {{"i1", Scalar::I1},
                                                              {"bool", Scalar::I1},
                                                              {"i8", Scalar::I8},
                                                              {"i16", Scalar::I16},
                                                              {"i32", Scalar::I32},
                                                              {"i64", Scalar::I64},
                                                              {"f16", Scalar::F16},
                                                              {"bf16", Scalar::BF16},
                                                              {"f32", Scalar::F32},
                                                              {"f64", Scalar::F64}};
    auto it = m.find(s);
    if(it == m.end())
        return std::nullopt;
    return it->second;
}

static std::string trim(const std::string& s)
{
    size_t b = s.find_first_not_of(" \t");
    size_t e = s.find_last_not_of(" \t");
    return b == std::string::npos ? std::string() : s.substr(b, e - b + 1);
}

std::optional<Type> parseType(const std::string& raw)
{
    std::string s = trim(raw);
    auto inner = [&](const char* prefix) -> std::optional<std::pair<std::string, std::string>> {
        size_t n = std::char_traits<char>::length(prefix);
        if(s.rfind(prefix, 0) != 0 || s.back() != '>')
            return std::nullopt;
        std::string body = s.substr(n, s.size() - n - 1);
        size_t comma = body.find(',');
        if(comma == std::string::npos)
            return std::nullopt;
        return std::make_pair(trim(body.substr(0, comma)), trim(body.substr(comma + 1)));
    };
    if(auto p = inner("ptr<"))
    {
        auto e = parseScalar(p->first);
        if(!e)
            return std::nullopt;
        static const std::unordered_map<std::string, Space> sp = {{"global", Space::Global},
                                                                  {"constant", Space::Constant},
                                                                  {"lds", Space::Lds},
                                                                  {"private", Space::Private},
                                                                  {"buffer", Space::Buffer}};
        auto it = sp.find(p->second);
        if(it == sp.end())
            return std::nullopt;
        return Type::pointerTy(*e, it->second);
    }
    if(auto v = inner("vec<"))
    {
        auto e = parseScalar(v->first);
        if(!e)
            return std::nullopt;
        const std::string& ls = v->second;
        if(ls.empty() || ls.size() > 4 || ls.find_first_not_of("0123456789") != std::string::npos)
            return std::nullopt;
        int n = std::atoi(ls.c_str());
        if(n < 1 || n > static_cast<int>(kMaxLanes))
            return std::nullopt;
        return Type::vectorTy(*e, static_cast<uint32_t>(n));
    }
    if(s == "void")
        return Type::voidTy();
    if(auto e = parseScalar(s))
        return Type::scalarTy(*e);
    return std::nullopt;
}

std::optional<AggType> parseAggType(const std::string& raw)
{
    std::string s = trim(raw);
    AggType a;
    // "[N x inner]" levels, outermost first.
    while(!s.empty() && s[0] == '[')
    {
        if(s.back() != ']' || a.dims.size() >= kMaxGepDepth)
            return std::nullopt;
        std::string body = trim(s.substr(1, s.size() - 2));
        size_t x = body.find(" x ");
        if(x == std::string::npos || x == 0 || x > 10)
            return std::nullopt;
        std::string n = body.substr(0, x);
        if(n.find_first_not_of("0123456789") != std::string::npos)
            return std::nullopt;
        uint64_t d = std::strtoull(n.c_str(), nullptr, 10);
        if(d < 1 || d > (uint64_t(1) << 32))
            return std::nullopt;
        a.dims.push_back(d);
        s = trim(body.substr(x + 3));
    }
    auto t = parseType(s);
    if(!t || !(t->isScalar() || t->isVector()))
        return std::nullopt;
    a.elem = *t;
    // Total size bounded (a GEP over a larger object is meaningless for one kernel's memory).
    uint64_t bytes = (scalarBits(t->scalar) + 7) / 8 * t->lanes;
    for(uint64_t d : a.dims)
    {
        if(bytes > (uint64_t(1) << 40) / d)
            return std::nullopt;
        bytes *= d;
    }
    return a;
}

std::string AggType::str() const
{
    std::string s = elem.str();
    for(size_t i = dims.size(); i-- > 0;)
        s = "[" + std::to_string(dims[i]) + " x " + s + "]";
    return s;
}

std::string Type::str() const
{
    switch(kind)
    {
    case Kind::Void:
        return "void";
    case Kind::Scalar:
        return scalarName(scalar);
    case Kind::Vector:
        return std::string("vec<") + scalarName(scalar) + "," + std::to_string(lanes) + ">";
    case Kind::Pointer:
    {
        const char* sp = space == Space::Global    ? "global"
                         : space == Space::Lds     ? "lds"
                         : space == Space::Private ? "private"
                         : space == Space::Buffer  ? "buffer"
                                                   : "constant";
        return std::string("ptr<") + scalarName(scalar) + "," + sp + ">";
    }
    }
    return "?";
}

const char* opName(OpKind k)
{
    switch(k)
    {
    case OpKind::ConstInt:
        return "const";
    case OpKind::ConstFloat:
        return "const";
    case OpKind::Add:
        return "add";
    case OpKind::Sub:
        return "sub";
    case OpKind::Mul:
        return "mul";
    case OpKind::Div:
        return "div";
    case OpKind::Rem:
        return "rem";
    case OpKind::Min:
        return "min";
    case OpKind::Max:
        return "max";
    case OpKind::And:
        return "and";
    case OpKind::Or:
        return "or";
    case OpKind::Xor:
        return "xor";
    case OpKind::Shl:
        return "shl";
    case OpKind::Shr:
        return "shr";
    case OpKind::Neg:
        return "neg";
    case OpKind::Not:
        return "not";
    case OpKind::Sqrt:
        return "sqrt";
    case OpKind::Rsqrt:
        return "rsqrt";
    case OpKind::Exp:
        return "exp";
    case OpKind::Exp2:
        return "exp2";
    case OpKind::Log:
        return "log";
    case OpKind::Log2:
        return "log2";
    case OpKind::Abs:
        return "abs";
    case OpKind::Floor:
        return "floor";
    case OpKind::Ceil:
        return "ceil";
    case OpKind::Fma:
        return "fma";
    case OpKind::Opaque:
        return "opaque";
    case OpKind::Cmp:
        return "cmp";
    case OpKind::Select:
        return "select";
    case OpKind::Cast:
        return "cast";
    case OpKind::Bitcast:
        return "bitcast";
    case OpKind::PtrAdd:
        return "ptr_add";
    case OpKind::Load:
        return "load";
    case OpKind::Store:
        return "store";
    case OpKind::AtomicAdd:
        return "atomic_add";
    case OpKind::LdsAlloc:
        return "lds_alloc";
    case OpKind::VarAlloc:
        return "var_alloc";
    case OpKind::VecSplat:
        return "vec_splat";
    case OpKind::VecExtract:
        return "vec_extract";
    case OpKind::VecInsert:
        return "vec_insert";
    case OpKind::VecBuild:
        return "vec_build";
    case OpKind::ThreadId:
        return "thread_id";
    case OpKind::BlockId:
        return "block_id";
    case OpKind::Barrier:
        return "barrier";
    case OpKind::Intrinsic:
        return "intrinsic";
    case OpKind::For:
        return "for";
    case OpKind::If:
        return "if";
    case OpKind::Return:
        return "return";
    case OpKind::Yield:
        return "yield";
    case OpKind::Gep:
        return "gep";
    case OpKind::AtomicRmw:
        return "atomic";
    case OpKind::AtomicCas:
        return "atomic_cas";
    case OpKind::Fence:
        return "fence";
    case OpKind::Repeat:
        return "repeat";
    case OpKind::InlineAsm:
        return "asm";
    case OpKind::Shuffle:
        return "shuffle";
    case OpKind::Call:
        return "call";
    case OpKind::FuncRet:
        return "func_ret";
    }
    return "?";
}

const char* rmwName(RmwOp o)
{
    static const char* n[] = {"add",
                              "sub",
                              "and",
                              "or",
                              "xor",
                              "xchg",
                              "max",
                              "min",
                              "umax",
                              "umin",
                              "fadd",
                              "fsub",
                              "fmax",
                              "fmin"};
    return n[static_cast<int>(o)];
}

const char* orderingName(Ordering o)
{
    static const char* n[] = {"not_atomic", "relaxed", "acquire", "release", "acq_rel", "seq_cst"};
    return n[static_cast<int>(o)];
}

const char* scopeName(SyncScope s)
{
    static const char* n[] = {"system", "agent", "workgroup", "wave", "cluster"};
    return n[static_cast<int>(s)];
}

std::string checkMemAttrs(OpKind k, const MemAttrs& m, const Type& vt, bool isLoad)
{
    using O = Ordering;
    auto in = [](O o, std::initializer_list<O> set) {
        for(O x : set)
            if(x == o)
                return true;
        return false;
    };
    const char* what = k == OpKind::AtomicRmw   ? "atomic"
                       : k == OpKind::AtomicCas ? "atomic_cas"
                       : k == OpKind::Fence     ? "fence"
                       : isLoad                 ? "atomic load"
                                                : "atomic store";
    const bool atomic = m.ordering != O::NotAtomic;
    // Orderings per op (LLVM LangRef).
    if(k == OpKind::AtomicRmw
       && !in(m.ordering, {O::Monotonic, O::Acquire, O::Release, O::AcqRel, O::SeqCst}))
        return std::string(what) + ": order must be relaxed, acquire, release, acq_rel or seq_cst";
    if(k == OpKind::AtomicCas)
    {
        if(!in(m.ordering, {O::Monotonic, O::Acquire, O::Release, O::AcqRel, O::SeqCst}))
            return std::string(what)
                   + ": order must be relaxed, acquire, release, acq_rel or seq_cst";
        if(!in(m.failOrdering, {O::Monotonic, O::Acquire, O::SeqCst}))
            return std::string(what)
                   + ": fail_order must be relaxed, acquire or seq_cst (a failed exchange does not "
                     "write)";
    }
    if(k == OpKind::Fence && !in(m.ordering, {O::Acquire, O::Release, O::AcqRel, O::SeqCst}))
        return std::string(what)
               + ": order must be acquire, release, acq_rel or seq_cst (a relaxed fence orders "
                 "nothing)";
    if((k == OpKind::Load || k == OpKind::Store) && atomic)
    {
        if(isLoad && !in(m.ordering, {O::Monotonic, O::Acquire, O::SeqCst}))
            return std::string(what)
                   + ": order must be relaxed, acquire or seq_cst (a load cannot release)";
        if(!isLoad && !in(m.ordering, {O::Monotonic, O::Release, O::SeqCst}))
            return std::string(what)
                   + ": order must be relaxed, release or seq_cst (a store cannot acquire)";
    }
    if((k == OpKind::Load || k == OpKind::Store) && !atomic && m.scope != SyncScope::System)
        return "load/store: a scope needs an atomic order";
    // Metadata each op can carry.
    const uint16_t atomicMd = MdNoFineGrained | MdNoRemote | MdIgnoreDenormal;
    if((k == OpKind::AtomicRmw || k == OpKind::AtomicCas) && (m.md & ~atomicMd))
        return std::string(what) + ": md may be no_fine_grained, no_remote, ignore_denormal";
    if(k == OpKind::AtomicCas && (m.md & MdIgnoreDenormal))
        return std::string(what)
               + ": ignore_denormal applies to float read-modify-write atomics only";
    if(k == OpKind::AtomicRmw && (m.md & MdIgnoreDenormal) && !vt.isFloatElem())
        return std::string(what) + ": ignore_denormal applies to float atomics only";
    if(k == OpKind::Fence && m.md)
        return "fence: takes no md";
    if(k == OpKind::Load && (m.md & ~(MdInvariantLoad | MdLastUse | MdNontemporal)))
        return "load: md may be invariant_load, last_use or nontemporal (no_fine_grained / "
               "no_remote are for atomics)";
    if(k == OpKind::Load && atomic && m.md)
        return "atomic load: takes no md";
    if(k == OpKind::Store && (m.md & ~MdNontemporal))
        return "store: md may be nontemporal";
    if(k == OpKind::Store && atomic && m.md)
        return "atomic store: takes no md";
    return {};
}

static const char* predName(int64_t p)
{
    static const char* names[] = {
        "lt", "le", "gt", "ge", "eq", "ne", "ord", "uno", "one", "ueq", "ult", "ule", "ugt", "uge"};
    return (p >= 0 && p < 14) ? names[p] : "?";
}

// ---------------------------------------------------------------- Builder

Builder::Builder(Kernel& k)
    : k_(k)
{
    stack_.push_back(&k_.body);
}

void Builder::fail(const std::string& msg)
{
    if(error_.empty())
        error_ = msg;
}

Value* Builder::newValue(Type t, const std::string& hint)
{
    auto v = std::make_unique<Value>();
    v->id = static_cast<uint32_t>(k_.values.size());
    v->type = t;
    v->hint = hint;
    v->scope = stack_.empty() ? nullptr : stack_.back();
    v->func = currentFunc();
    if(loc_)
        v->loc = loc_();
    k_.values.push_back(std::move(v));
    return k_.values.back().get();
}

Value* Builder::poison(Type t)
{
    return newValue(t, "poison");
}

Op* Builder::newOp(OpKind kind, bool inRegion)
{
    if(k_.ops.size() == kMaxOps)
        fail("kernel too large: more than " + std::to_string(kMaxOps) + " BIR ops"
             + " (a Lua loop is unrolling too much; use jitkc.for_ for device loops)");
    auto op = std::make_unique<Op>();
    op->kind = kind;
    op->fmf = fmf_;
    op->irFlags = irFlags_;
    if(loc_)
        op->loc = loc_();
    if(kind == OpKind::Load || kind == OpKind::Store || kind == OpKind::AtomicRmw
       || kind == OpKind::AtomicCas || kind == OpKind::AtomicAdd || kind == OpKind::Intrinsic)
    {
        op->aliasScopes = aliasScopes_;
        op->noalias = noalias_;
    }
    k_.ops.push_back(std::move(op));
    Op* raw = k_.ops.back().get();
    if(inRegion)
        stack_.back()->ops.push_back(raw);
    return raw;
}

bool Builder::check(Value* v, const char* what)
{
    if(!ok())
        return false;
    if(v == nullptr)
    {
        fail(std::string(what) + ": missing operand");
        return false;
    }
    return true;
}

Value* Builder::param(const std::string& name, Type t, ParamAttrs attrs)
{
    Param p;
    p.name = name;
    p.type = t;
    p.attrs = attrs;
    p.value = newValue(t, name);
    p.value->scope = nullptr;
    p.value->loc.clear();
    k_.params.push_back(p);
    return p.value;
}

std::vector<Value*> Builder::structParam(const std::string& name,
                                         const std::vector<std::pair<std::string, Type>>& fields)
{
    Param p;
    p.name = name;
    std::vector<Value*> out;
    for(const auto& [fname, ft] : fields)
    {
        if(!ft.isScalar())
            fail("struct param '" + name + "': field '" + fname + "' must be a scalar, got "
                 + ft.str());
        ParamField f;
        f.name = fname;
        f.type = ft;
        f.value = newValue(ft, fname);
        f.value->scope = nullptr;
        f.value->loc.clear();
        out.push_back(f.value);
        p.fields.push_back(f);
    }
    if(p.fields.empty())
        fail("struct param '" + name + "' has no fields");
    k_.params.push_back(p);
    return out;
}

Value* Builder::constInt(Type t, int64_t v)
{
    if(!ok())
        return poison(t);
    if(t.isPointer() || t.isFloatElem())
    {
        fail("const int with non-integer type " + t.str());
        return poison(t);
    }
    return internConst(OpKind::ConstInt, t, v, 0.0);
}

// Constants are interned: one op and one value per distinct (type, value) in the kernel, held in
// Kernel::consts outside every region, so any region or device function may use them (like LLVM's
// uniqued constants, which the emitter returns for each of them anyway). A float is keyed by its bit
// pattern (0.0 and -0.0, and NaN payloads, stay distinct). The value's location is its first use.
Value* Builder::internConst(OpKind k, Type t, int64_t bits, double fv)
{
    uint64_t fbits = 0;
    static_assert(sizeof(fbits) == sizeof(fv));
    std::memcpy(&fbits, &fv, sizeof(fv));
    const std::string key
        = t.str()
          + (k == OpKind::ConstInt ? " i " + std::to_string(bits) : " f " + std::to_string(fbits));
    if(auto it = consts_.find(key); it != consts_.end())
        return it->second;
    Op* op = newOp(k, false);
    if(!ok())
        return poison(t);
    op->intAttr = k == OpKind::ConstInt ? bits : 0;
    op->floatAttr = fv;
    op->result = newValue(t);
    op->result->scope = nullptr;
    op->result->func = kFuncGlobal;
    k_.consts.push_back(op);
    consts_.emplace(key, op->result);
    return op->result;
}

Value* Builder::constFloat(Type t, double v)
{
    if(!ok())
        return poison(t);
    if(!t.isFloatElem() || t.isPointer())
    {
        fail("const float with non-float type " + t.str());
        return poison(t);
    }
    return internConst(OpKind::ConstFloat, t, 0, v);
}

Value* Builder::binary(OpKind k, Value* a, Value* b, bool isUnsigned)
{
    if(!check(a, opName(k)) || !check(b, opName(k)))
        return poison(a ? a->type : Type::scalarTy(Scalar::I32));
    if(a->type != b->type)
    {
        fail(std::string(opName(k)) + ": operand types differ (" + a->type.str() + " vs "
             + b->type.str() + ")");
        return poison(a->type);
    }
    if(a->type.isPointer())
    {
        fail(std::string(opName(k)) + ": pointer operand; use ptr_add / indexing");
        return poison(a->type);
    }
    bool bitwise = k == OpKind::And || k == OpKind::Or || k == OpKind::Xor || k == OpKind::Shl
                   || k == OpKind::Shr;
    if(bitwise && a->type.isFloatElem())
    {
        fail(std::string(opName(k)) + ": bitwise op on float type " + a->type.str());
        return poison(a->type);
    }
    if(isUnsigned
       && (a->type.isFloatElem()
           || (k != OpKind::Div && k != OpKind::Rem && k != OpKind::Shr && k != OpKind::Min
               && k != OpKind::Max)))
    {
        fail(std::string("unsigned ") + opName(k)
             + ": only integer div, rem, shr, min and max have an unsigned form (got "
             + a->type.str() + ")");
        return poison(a->type);
    }
    Op* op = newOp(k);
    op->isUnsigned = isUnsigned;
    op->operands = {a, b};
    op->result = newValue(a->type);
    return op->result;
}

Value* Builder::unary(OpKind k, Value* a)
{
    if(!check(a, opName(k)))
        return poison(Type::scalarTy(Scalar::F32));
    bool floatOnly = k == OpKind::Sqrt || k == OpKind::Rsqrt || k == OpKind::Exp
                     || k == OpKind::Exp2 || k == OpKind::Log || k == OpKind::Log2
                     || k == OpKind::Floor || k == OpKind::Ceil;
    if(floatOnly && !a->type.isFloatElem())
    {
        fail(std::string(opName(k)) + ": needs a float operand, got " + a->type.str());
        return poison(a->type);
    }
    if(k == OpKind::Not && a->type.isFloatElem())
    {
        fail("not: needs an integer/bool operand");
        return poison(a->type);
    }
    Op* op = newOp(k);
    op->operands = {a};
    op->result = newValue(a->type);
    return op->result;
}

Value* Builder::fma(Value* a, Value* b, Value* c)
{
    if(!check(a, "fma") || !check(b, "fma") || !check(c, "fma"))
        return poison(Type::scalarTy(Scalar::F32));
    if(a->type != b->type || a->type != c->type || !a->type.isFloatElem())
    {
        fail("fma: operands must share one float type");
        return poison(a->type);
    }
    Op* op = newOp(OpKind::Fma);
    op->operands = {a, b, c};
    op->result = newValue(a->type);
    return op->result;
}

Value* Builder::opaque(Value* v, char regClass, bool sideEffect)
{
    if(!check(v, "opaque"))
        return poison(Type::scalarTy(Scalar::F32));
    const uint32_t bits
        = v->type.isPointer() || v->type.isVoid() ? 0 : scalarBits(v->type.scalar) * v->type.lanes;
    if(bits < 16 || bits > 64 || (bits == 64 && v->type.lanes != 1)
       || scalarBits(v->type.scalar) < 16)
    {
        fail("opaque: a 16-, 32- or 64-bit scalar register value only (got " + v->type.str() + ")");
        return poison(v->type);
    }
    if(regClass != 'v' && regClass != 's')
    {
        fail("opaque: register class must be \"v\" or \"s\"");
        return poison(v->type);
    }
    Op* op = newOp(OpKind::Opaque);
    op->intAttr = (regClass == 's' ? 1 : 0) | (sideEffect ? 0 : 2);
    op->operands = {v};
    op->result = newValue(v->type);
    return op->result;
}

Value* Builder::cmp(CmpPred p, Value* a, Value* b, bool isUnsigned)
{
    if(!check(a, "cmp") || !check(b, "cmp"))
        return poison(Type::scalarTy(Scalar::I1));
    if(a->type != b->type || a->type.isPointer())
    {
        fail("cmp: operand types differ or are pointers (" + a->type.str() + " vs " + b->type.str()
             + ")");
        return poison(Type::scalarTy(Scalar::I1));
    }
    if(isUnsigned && a->type.isFloatElem())
    {
        fail("unsigned cmp: needs integer operands, got " + a->type.str());
        return poison(Type::scalarTy(Scalar::I1));
    }
    if(p >= CmpPred::Ord && !a->type.isFloatElem())
    {
        fail(std::string("fcmp ") + predName(static_cast<int64_t>(p))
             + ": needs float operands, got " + a->type.str());
        return poison(Type::scalarTy(Scalar::I1));
    }
    Op* op = newOp(OpKind::Cmp);
    op->isUnsigned = isUnsigned;
    op->intAttr = static_cast<int64_t>(p);
    op->operands = {a, b};
    op->result = newValue(a->type.isVector() ? Type::vectorTy(Scalar::I1, a->type.lanes)
                                             : Type::scalarTy(Scalar::I1));
    return op->result;
}

Value* Builder::shuffle(Value* a, Value* b, const std::vector<int>& mask)
{
    if(!check(a, "shuffle") || !check(b, "shuffle"))
        return poison(Type::vectorTy(Scalar::F32, 2));
    if(!a->type.isVector() || a->type != b->type)
    {
        fail("shuffle: needs two vectors of one type, got " + a->type.str() + " and "
             + b->type.str());
        return poison(a->type);
    }
    const int n = static_cast<int>(a->type.lanes);
    if(mask.size() < 2 || mask.size() > kMaxLanes)
    {
        fail("shuffle: the mask must have 2.." + std::to_string(kMaxLanes)
             + " lanes (one lane: v:extract(i))");
        return poison(a->type);
    }
    std::string text;
    for(int m : mask)
    {
        if(m < -1 || m >= 2 * n)
        {
            fail("shuffle: mask lane " + std::to_string(m) + " is outside -1.."
                 + std::to_string(2 * n - 1) + " (lanes of a, then of b; -1 = poison)");
            return poison(a->type);
        }
        text += (text.empty() ? "" : ",") + std::to_string(m);
    }
    Op* op = newOp(OpKind::Shuffle);
    op->operands = {a, b};
    op->strAttr = text;
    op->result = newValue(Type::vectorTy(a->type.scalar, static_cast<uint32_t>(mask.size())));
    return op->result;
}

Value* Builder::trunc(Value* v, Type to)
{
    if(!check(v, "trunc"))
        return poison(to);
    if(!v->type.isIntElem() || v->type.isPointer() || !to.isIntElem() || to.isPointer()
       || to.isVoid() || v->type.kind != to.kind || v->type.lanes != to.lanes
       || scalarBits(to.scalar) >= scalarBits(v->type.scalar))
    {
        fail("trunc: an integer to a narrower integer of equal lane count (" + v->type.str()
             + " -> " + to.str() + ")");
        return poison(to);
    }
    Op* op = newOp(OpKind::Cast);
    op->intAttr = 1; // trunc, not cast's != 0 for i1
    op->operands = {v};
    op->result = newValue(to);
    return op->result;
}

Value* Builder::select(Value* c, Value* a, Value* b)
{
    if(!check(c, "select") || !check(a, "select") || !check(b, "select"))
        return poison(a ? a->type : Type::scalarTy(Scalar::I32));
    if(a->type != b->type || c->type.scalar != Scalar::I1)
    {
        fail("select: needs an i1 condition and equal value types");
        return poison(a->type);
    }
    Op* op = newOp(OpKind::Select);
    op->operands = {c, a, b};
    op->result = newValue(a->type);
    return op->result;
}

Value* Builder::cast(Value* v, Type to)
{
    if(!check(v, "cast"))
        return poison(to);
    if(v->type.isPointer() || to.isPointer() || to.isVoid())
    {
        fail("cast: pointers are not castable (" + v->type.str() + " -> " + to.str() + ")");
        return poison(to);
    }
    if(v->type.lanes != to.lanes || v->type.kind != to.kind)
    {
        fail("cast: lane counts differ (" + v->type.str() + " -> " + to.str() + ")");
        return poison(to);
    }
    if(v->type == to)
        return v;
    Op* op = newOp(OpKind::Cast);
    op->operands = {v};
    op->result = newValue(to);
    return op->result;
}

Value* Builder::ucast(Value* v, Type to)
{
    if(!check(v, "ucast"))
        return poison(to);
    if(v->type.isPointer() || to.isPointer() || to.isVoid() || v->type.lanes != to.lanes
       || v->type.kind != to.kind || (v->type.isFloatElem() && to.isFloatElem()))
    {
        fail("ucast: an unsigned int<->int / int<->float conversion of equal lane counts ("
             + v->type.str() + " -> " + to.str() + ")");
        return poison(to);
    }
    if(v->type == to)
        return v;
    Op* op = newOp(OpKind::Cast);
    op->isUnsigned = true;
    op->operands = {v};
    op->result = newValue(to);
    return op->result;
}

Value* Builder::bitcast(Value* v, Type to)
{
    if(!check(v, "bitcast"))
        return poison(to);
    // Pointers: reinterpret the pointee (same address space; opaque pointers make it free), or
    // take the address as an i64 (ptrtoint) for null tests and address arithmetic.
    if(v->type.isPointer())
    {
        bool sameSpace = to.isPointer() && to.space == v->type.space;
        // i64, or i32 (LLVM ptrtoint truncates: the 32-bit LDS / private offsets)
        bool toAddr = to.isScalar() && (to.scalar == Scalar::I64 || to.scalar == Scalar::I32);
        if(!sameSpace && !toAddr)
        {
            fail("bitcast: a pointer reinterprets only to a pointer in the same address space or "
                 "to i64 / i32 ("
                 + v->type.str() + " -> " + to.str() + ")");
            return poison(to);
        }
        Op* op = newOp(OpKind::Bitcast);
        op->operands = {v};
        op->result = newValue(to);
        return op->result;
    }
    uint32_t fromBits = scalarBits(v->type.scalar) * v->type.lanes;
    // An integer address to a pointer (inttoptr): i64 to any address space, i32 to the 32-bit LDS and
    // private spaces.
    if(to.isPointer() && v->type.isScalar() && v->type.isIntElem()
       && (v->type.scalar == Scalar::I64
           || (v->type.scalar == Scalar::I32
               && (to.space == Space::Lds || to.space == Space::Private))))
    {
        Op* op = newOp(OpKind::Bitcast);
        op->operands = {v};
        op->result = newValue(to);
        return op->result;
    }
    uint32_t toBits = to.isPointer() ? 64 : scalarBits(to.scalar) * to.lanes;
    if(fromBits != toBits || to.isPointer())
    {
        fail("bitcast: sizes differ or pointer involved (" + v->type.str() + " -> " + to.str()
             + ")");
        return poison(to);
    }
    Op* op = newOp(OpKind::Bitcast);
    op->operands = {v};
    op->result = newValue(to);
    return op->result;
}

Value* Builder::ptrAdd(Value* p, Value* idx)
{
    if(!check(p, "ptr_add") || !check(idx, "ptr_add"))
        return poison(p ? p->type : Type::pointerTy(Scalar::F32, Space::Global));
    if(!p->type.isPointer() || !idx->type.isScalar() || !idx->type.isIntElem())
    {
        fail("ptr_add: needs (pointer, integer index), got (" + p->type.str() + ", "
             + idx->type.str() + ")");
        return poison(p->type);
    }
    if(p->type.space == Space::Buffer)
    {
        fail("ptr_add: " + p->type.str()
             + " is a buffer resource, not an address; use llvm.amdgcn.raw.ptr.buffer.* with an "
               "offset");
        return poison(p->type);
    }
    Op* op = newOp(OpKind::PtrAdd);
    op->operands = {p, idx};
    op->result = newValue(p->type);
    return op->result;
}

Value* Builder::gep(Value* p, const std::string& aggType, const std::vector<Value*>& idx)
{
    Type fallback = Type::pointerTy(Scalar::I8, Space::Global);
    if(!check(p, "gep"))
        return poison(fallback);
    if(!p->type.isPointer() || p->type.space == Space::Buffer)
    {
        fail("gep: needs an address pointer (not a buffer resource), got " + p->type.str());
        return poison(p->type.isPointer() ? p->type : fallback);
    }
    auto a = parseAggType(aggType);
    if(!a)
    {
        fail("gep: bad aggregate type '" + aggType
             + "' (nested arrays of a scalar or vector, at most " + std::to_string(kMaxGepDepth)
             + " levels: \"[64 x [72 x f16]]\", \"vec<f32,4>\", \"f16\")");
        return poison(p->type);
    }
    if(idx.empty() || idx.size() > a->dims.size() + 1)
    {
        fail("gep: " + std::to_string(idx.size()) + " indices for '" + a->str() + "' (1 to "
             + std::to_string(a->dims.size() + 1)
             + ": the first steps over whole objects, each further one descends a level)");
        return poison(p->type);
    }
    for(Value* i : idx)
        if(!check(i, "gep") || !i->type.isScalar() || !i->type.isIntElem()
           || i->type.scalar == Scalar::I1)
        {
            fail("gep: indices must be integer scalars");
            return poison(p->type);
        }
    Op* op = newOp(OpKind::Gep);
    op->operands = {p};
    op->operands.insert(op->operands.end(), idx.begin(), idx.end());
    op->strAttr = a->str();
    op->result = newValue(Type::pointerTy(a->elem.scalar, p->type.space));
    return op->result;
}

bool Builder::alignOk(uint32_t align, const char* what)
{
    if(align == 0 || ((align & (align - 1)) == 0 && align <= kMaxAlign))
        return true;
    fail(std::string(what) + ": alignment " + std::to_string(align)
         + " must be a power of two <= " + std::to_string(kMaxAlign));
    return false;
}

Value* Builder::load(Value* p, Type resultType, uint32_t align)
{
    if(!check(p, "load"))
        return poison(resultType);
    if(p->type.isPointer() && p->type.space == Space::Buffer)
    {
        fail("load: " + p->type.str()
             + " is a buffer resource, not an address; use llvm.amdgcn.raw.ptr.buffer.*");
        return poison(resultType);
    }
    if(!p->type.isPointer() || resultType.scalar != p->type.scalar || resultType.isPointer()
       || resultType.isVoid())
    {
        fail("load: result " + resultType.str() + " does not match pointer "
             + (p ? p->type.str() : "?"));
        return poison(resultType);
    }
    if(!alignOk(align, "load"))
        return poison(resultType);
    Op* op = newOp(OpKind::Load);
    op->operands = {p};
    op->align = align;
    op->result = newValue(resultType);
    return op->result;
}

void Builder::store(Value* p, Value* v, uint32_t align)
{
    if(!check(p, "store") || !check(v, "store"))
        return;
    if(p->type.isPointer() && p->type.space == Space::Buffer)
    {
        fail("store: " + p->type.str()
             + " is a buffer resource, not an address; use llvm.amdgcn.raw.ptr.buffer.*");
        return;
    }
    if(!p->type.isPointer() || v->type.isPointer() || v->type.scalar != p->type.scalar)
    {
        fail("store: value " + v->type.str() + " does not match pointer " + p->type.str());
        return;
    }
    if(!alignOk(align, "store"))
        return;
    Op* op = newOp(OpKind::Store);
    op->operands = {p, v};
    op->align = align;
}

Value* Builder::atomicAdd(Value* p, Value* v)
{
    if(!check(p, "atomic_add") || !check(v, "atomic_add"))
        return poison(Type::scalarTy(Scalar::F32));
    if(!p->type.isPointer() || !v->type.isScalar() || v->type.scalar != p->type.scalar)
    {
        fail("atomic_add: value " + v->type.str() + " does not match pointer " + p->type.str());
        return poison(v->type);
    }
    if(p->type.space == Space::Buffer)
    {
        fail("atomic_add: " + p->type.str() + " is a buffer resource, not an address");
        return poison(v->type);
    }
    Op* op = newOp(OpKind::AtomicAdd);
    op->operands = {p, v};
    op->result = newValue(v->type);
    return op->result;
}

// Element types an atomic may carry, by operation (LLVM atomicrmw: integers for the integer ops, floats
// for the F* ops, any 8-64-bit scalar for xchg; packed f16/bf16 pairs for fadd/fmax/fmin).
static std::string atomicTypeError(RmwOp o, const Type& t)
{
    const bool packed
        = t.isVector() && t.lanes == 2 && (t.scalar == Scalar::F16 || t.scalar == Scalar::BF16);
    const bool fop = o == RmwOp::FAdd || o == RmwOp::FSub || o == RmwOp::FMax || o == RmwOp::FMin;
    if(t.isVector() && !(packed && o == RmwOp::FAdd))
        return std::string("atomic ") + rmwName(o) + ": " + t.str()
               + " is not an atomic type (scalars; vec<f16,2> / vec<bf16,2> for add only)";
    if(t.isPointer() || t.isVoid())
        return std::string("atomic ") + rmwName(o) + ": " + t.str() + " is not an atomic type";
    const uint32_t bits = scalarBits(t.scalar);
    if(fop && !t.isFloatElem())
        return std::string("atomic ") + rmwName(o) + ": needs a float value, got " + t.str();
    if(!fop && o != RmwOp::Xchg && (t.isFloatElem() || (bits != 32 && bits != 64)))
        return std::string("atomic ") + rmwName(o) + ": needs an i32 or i64 value, got " + t.str();
    if(o == RmwOp::Xchg && (bits < 32 || t.scalar == Scalar::I1))
        return std::string("atomic xchg: needs a 32- or 64-bit value, got ") + t.str();
    return {};
}

static bool atomicSpace(Space s)
{
    return s == Space::Global || s == Space::Lds;
}

Value* Builder::atomicRmw(RmwOp o, Value* p, Value* v, const MemAttrs& m)
{
    if(!check(p, "atomic") || !check(v, "atomic"))
        return poison(v ? v->type : Type::scalarTy(Scalar::I32));
    if(!p->type.isPointer() || !atomicSpace(p->type.space) || v->type.scalar != p->type.scalar)
    {
        fail(std::string("atomic ") + rmwName(o)
             + ": needs a global or LDS pointer to the value's element type, got (" + p->type.str()
             + ", " + v->type.str() + ")");
        return poison(v->type);
    }
    if(auto e = atomicTypeError(o, v->type); !e.empty())
    {
        fail(e);
        return poison(v->type);
    }
    if(auto e = checkMemAttrs(OpKind::AtomicRmw, m, v->type, false); !e.empty())
    {
        fail(e);
        return poison(v->type);
    }
    Op* op = newOp(OpKind::AtomicRmw);
    op->intAttr = static_cast<int64_t>(o);
    op->mem = m;
    op->operands = {p, v};
    op->result = newValue(v->type);
    return op->result;
}

std::vector<Value*> Builder::atomicCas(Value* p, Value* expected, Value* desired, const MemAttrs& m)
{
    const Type t = expected ? expected->type : Type::scalarTy(Scalar::I32);
    std::vector<Value*> bad = {poison(t), poison(Type::scalarTy(Scalar::I1))};
    if(!check(p, "atomic_cas") || !check(expected, "atomic_cas") || !check(desired, "atomic_cas"))
        return bad;
    if(!p->type.isPointer() || !atomicSpace(p->type.space) || expected->type != desired->type
       || !t.isScalar() || t.isFloatElem()
       || (scalarBits(t.scalar) != 32 && scalarBits(t.scalar) != 64) || t.scalar != p->type.scalar)
    {
        fail("atomic_cas: needs a global or LDS pointer and two i32 or two i64 values of its "
             "element type, got ("
             + p->type.str() + ", " + expected->type.str() + ", " + desired->type.str()
             + "); compare floats as their bits (bitcast)");
        return bad;
    }
    if(auto e = checkMemAttrs(OpKind::AtomicCas, m, t, false); !e.empty())
    {
        fail(e);
        return bad;
    }
    Op* op = newOp(OpKind::AtomicCas);
    op->mem = m;
    op->operands = {p, expected, desired};
    op->results = {newValue(t, "old"), newValue(Type::scalarTy(Scalar::I1), "ok")};
    return op->results;
}

void Builder::fence(Ordering o, SyncScope sc)
{
    if(!ok())
        return;
    MemAttrs m;
    m.ordering = o;
    m.scope = sc;
    if(auto e = checkMemAttrs(OpKind::Fence, m, Type::voidTy(), false); !e.empty())
    {
        fail(e);
        return;
    }
    newOp(OpKind::Fence)->mem = m;
}

// An atomic load/store moves one scalar of 8-64 bits at its natural alignment (LLVM requires a
// power-of-two size; the AMDGPU memory model covers global and LDS).
static std::string
    atomicAccessError(const char* what, const Value* p, const Type& t, uint32_t align)
{
    const uint32_t bits = t.isScalar() ? scalarBits(t.scalar) : 0;
    if(!t.isScalar() || bits < 8 || t.scalar == Scalar::I1)
        return std::string(what) + ": an atomic access moves one 8- to 64-bit scalar, got "
               + t.str();
    if(!atomicSpace(p->type.space))
        return std::string(what) + ": atomic accesses address global or LDS memory, got "
               + p->type.str();
    if(align && align < bits / 8)
        return std::string(what) + ": an atomic access needs natural alignment ("
               + std::to_string(bits / 8) + " bytes), got " + std::to_string(align);
    return {};
}

Value* Builder::load(Value* p, Type resultType, uint32_t align, const MemAttrs& m)
{
    Value* r = load(p, resultType, align);
    if(!ok())
        return r;
    std::string e = checkMemAttrs(OpKind::Load, m, resultType, true);
    if(e.empty() && m.ordering != Ordering::NotAtomic)
        e = atomicAccessError("atomic load", p, resultType, align);
    if(!e.empty())
    {
        fail(e);
        return poison(resultType);
    }
    k_.ops.back()->mem = m;
    return r;
}

void Builder::store(Value* p, Value* v, uint32_t align, const MemAttrs& m)
{
    store(p, v, align);
    if(!ok())
        return;
    std::string e = checkMemAttrs(OpKind::Store, m, v->type, false);
    if(e.empty() && m.ordering != Ordering::NotAtomic)
        e = atomicAccessError("atomic store", p, v->type, align);
    if(!e.empty())
    {
        fail(e);
        return;
    }
    k_.ops.back()->mem = m;
}

Value* Builder::inlineAsm(const std::string& text,
                          const std::string& constraints,
                          Type result,
                          const std::vector<Value*>& args,
                          bool sideEffects)
{
    std::vector<Value*> r
        = inlineAsm(text,
                    constraints,
                    result.isVoid() ? std::vector<Type>{} : std::vector<Type>{result},
                    args,
                    sideEffects);
    return r.empty() ? (result.isVoid() ? nullptr : poison(result)) : r[0];
}

// The rules of LLVM's InlineAsm::verify (and of the matching-constraint parse) on a constraint string, so an
// asm the backend would reject or crash on is a diagnostic: entries "=..." (outputs, one value each; "=*" is an
// indirect output, which takes a pointer argument instead), inputs, "~{...}" clobbers, in that order. "" when valid.
static std::string checkAsmConstraints(const std::string& cons,
                                       const std::vector<Type>& results,
                                       const std::vector<Value*>& args)
{
    std::vector<std::string> entries;
    if(!cons.empty())
    {
        size_t pos = 0;
        while(true)
        {
            size_t c = cons.find(',', pos);
            entries.push_back(
                cons.substr(pos, c == std::string::npos ? std::string::npos : c - pos));
            if(c == std::string::npos)
                break;
            pos = c + 1;
        }
    }
    size_t outs = 0, ins = 0, clobbers = 0;
    std::vector<std::pair<size_t, size_t>> tied; // (input index, output index)
    for(size_t i = 0; i < entries.size(); ++i)
    {
        const std::string& e = entries[i];
        const std::string at = "constraint #" + std::to_string(i + 1) + " '" + e + "'";
        if(e.empty())
            return at + " is empty";
        if(e[0] == '+')
            return at
                   + ": LLVM has no read-write constraint; write an output and a tied input "
                     "(\"=v\" ... \"0\")";
        if(e[0] == '!')
            return at + ": label constraints are not supported";
        if(e[0] == '~')
        {
            ++clobbers;
            continue;
        }
        const bool output = e[0] == '=';
        const bool indirect = output && e.size() > 1 && e[1] == '*';
        if(output && !indirect)
        {
            if(ins || clobbers)
                return at + ": an output constraint after an input or clobber (outputs come first)";
            ++outs;
            continue;
        }
        if(clobbers)
            return at + ": an input constraint after a clobber (inputs come before clobbers)";
        const std::string code = indirect ? e.substr(2) : e;
        if(!code.empty() && std::isdigit(static_cast<unsigned char>(code[0])))
        {
            size_t used = 0;
            unsigned long k = 0;
            try
            {
                k = std::stoul(code, &used);
            }
            catch(...)
            {
                used = 0;
            }
            if(used != code.size())
                return at + ": a tied input is the number of an output";
            if(k >= outs)
                return at + ": ties to output " + std::to_string(k) + ", but there "
                       + (outs == 1 ? "is " : "are ") + std::to_string(outs)
                       + " output(s) before it";
            tied.emplace_back(ins, k);
        }
        ++ins;
    }
    if(outs != results.size())
        return std::to_string(outs) + " output constraint(s) for " + std::to_string(results.size())
               + " result type(s) (one \"=...\" per result, in order)";
    if(ins != args.size())
        return std::to_string(ins) + " input constraint(s) for " + std::to_string(args.size())
               + " argument(s)";
    for(auto [in, out] : tied)
        if(args[in]->type != results[out])
            return "input #" + std::to_string(in + 1) + " is tied to output " + std::to_string(out)
                   + " but is " + args[in]->type.str() + ", not " + results[out].str()
                   + " (a tied input has its output's type)";
    return {};
}

std::vector<Value*> Builder::inlineAsm(const std::string& text,
                                       const std::string& constraints,
                                       const std::vector<Type>& results,
                                       const std::vector<Value*>& args,
                                       bool sideEffects)
{
    auto poisonAll = [&] {
        std::vector<Value*> out;
        for(const Type& t : results)
            out.push_back(poison(t));
        return out;
    };
    if(!ok())
        return poisonAll();
    for(Value* a : args)
        if(!check(a, "asm"))
            return poisonAll();
    if(text.size() > 4096 || constraints.size() > 1024 || text.find('\0') != std::string::npos
       || constraints.find('\0') != std::string::npos)
    {
        fail("asm: text up to 4096 and constraints up to 1024 characters, without NUL");
        return poisonAll();
    }
    if(results.size() > kMaxAsmResults)
    {
        fail("asm: " + std::to_string(results.size()) + " results, more than "
             + std::to_string(kMaxAsmResults));
        return poisonAll();
    }
    for(size_t i = 0; i < results.size(); ++i)
        if(results[i].isVoid())
        {
            fail("asm: result type #" + std::to_string(i + 1)
                 + " is void (a void asm takes no result types)");
            return poisonAll();
        }
    if(auto e = checkAsmConstraints(constraints, results, args); !e.empty())
    {
        fail("asm: " + e + ", in \"" + constraints + "\"");
        return poisonAll();
    }
    Op* op = newOp(OpKind::InlineAsm);
    op->strAttr = text;
    op->strAttr2 = constraints;
    op->intAttr = sideEffects ? 1 : 0;
    op->operands = args;
    std::vector<Value*> out;
    if(results.size() == 1)
        out.push_back(op->result = newValue(results[0]));
    else
        for(const Type& t : results)
        {
            op->results.push_back(newValue(t));
            out.push_back(op->results.back());
        }
    return out;
}

void Builder::beginRepeat()
{
    if(!ok())
        return;
    Op* op = newOp(OpKind::Repeat);
    op->regions.push_back(std::make_unique<Region>());
    op->regions[0]->parent = stack_.back();
    stack_.push_back(op->regions[0].get());
    openKinds_.push_back(OpKind::Repeat);
}

void Builder::endRepeat(Value* done)
{
    if(!ok())
        return;
    if(openKinds_.empty() || openKinds_.back() != OpKind::Repeat)
    {
        fail("end_repeat without a matching repeat");
        return;
    }
    if(!check(done, "repeat_until") || done->type != Type::scalarTy(Scalar::I1))
    {
        fail("repeat_until: the body must return the exit condition, an i1 device value"
             + (done ? std::string(" (got ") + done->type.str() + ")" : std::string()));
        return;
    }
    newOp(OpKind::Yield)->operands = {done};
    openKinds_.pop_back();
    stack_.pop_back();
}

static bool identifier(const std::string& n, size_t maxLen)
{
    if(n.empty() || n.size() > maxLen || !std::isalpha(static_cast<unsigned char>(n[0])))
        return false;
    for(char c : n)
        if(!std::isalnum(static_cast<unsigned char>(c)) && c != '_')
            return false;
    return true;
}

Value* Builder::ldsAlloc(Scalar elem, int64_t count, const std::string& name)
{
    Type t = Type::pointerTy(elem, Space::Lds);
    if(!ok())
        return poison(t);
    if(count <= 0 || count > (int64_t(1) << 32))
    {
        fail("lds_alloc: count must be in 1..2^32, got " + std::to_string(count));
        return poison(t);
    }
    if(!name.empty())
    {
        if(!identifier(name, 64))
        {
            fail("lds_alloc: name '" + name
                 + "' must be an identifier (a letter, then letters, digits or _; at most 64)");
            return poison(t);
        }
        for(const auto& o : k_.ops)
            if(o->kind == OpKind::LdsAlloc && o->strAttr == name)
            {
                fail("lds_alloc: the kernel already has an LDS array named '" + name + "'"
                     + (o->loc.empty() ? "" : " (allocated at " + o->loc + ")"));
                return poison(t);
            }
    }
    // A static array (a module global): its op may sit in any region, its value is usable everywhere.
    Op* op = newOp(OpKind::LdsAlloc);
    op->intAttr = count;
    op->strAttr = name.empty() ? std::to_string(k_.ldsAuto++) : name;
    op->result = newValue(t);
    op->result->scope = nullptr;
    op->result->func = kFuncGlobal;
    return op->result;
}

Value* Builder::varAlloc(Type t)
{
    Type pt = Type::pointerTy(t.scalar, Space::Private);
    pt.lanes = t.lanes;
    if(!ok())
        return poison(pt);
    if(t.isPointer() || t.isVoid())
    {
        fail("var: element type must be a scalar or vector, got " + t.str());
        return poison(pt);
    }
    Op* op = newOp(OpKind::VarAlloc);
    op->result = newValue(pt);
    return op->result;
}

Value* Builder::vecSplat(Value* s, uint32_t lanes)
{
    if(!check(s, "vec_splat"))
        return poison(Type::vectorTy(Scalar::F32, lanes));
    if(!s->type.isScalar())
    {
        fail("vec_splat: needs a scalar");
        return poison(s->type);
    }
    if(lanes < 1 || lanes > kMaxLanes)
    {
        fail("vec_splat: lanes must be 1.." + std::to_string(kMaxLanes) + ", got "
             + std::to_string(lanes));
        return poison(s->type);
    }
    Op* op = newOp(OpKind::VecSplat);
    op->operands = {s};
    op->result = newValue(Type::vectorTy(s->type.scalar, lanes));
    return op->result;
}

Value* Builder::vecExtract(Value* v, int64_t idx)
{
    if(!check(v, "vec_extract"))
        return poison(Type::scalarTy(Scalar::F32));
    if(!v->type.isVector() || idx < 0 || idx >= v->type.lanes)
    {
        fail("vec_extract: index " + std::to_string(idx) + " out of range for " + v->type.str());
        return poison(v->type.elementType());
    }
    Op* op = newOp(OpKind::VecExtract);
    op->operands = {v};
    op->intAttr = idx;
    op->result = newValue(v->type.elementType());
    return op->result;
}

Value* Builder::vecInsert(Value* v, Value* s, int64_t idx)
{
    if(!check(v, "vec_insert") || !check(s, "vec_insert"))
        return poison(Type::scalarTy(Scalar::F32));
    if(!v->type.isVector() || s->type != v->type.elementType() || idx < 0 || idx >= v->type.lanes)
    {
        fail("vec_insert: bad operands for " + v->type.str());
        return poison(v->type);
    }
    Op* op = newOp(OpKind::VecInsert);
    op->operands = {v, s};
    op->intAttr = idx;
    op->result = newValue(v->type);
    return op->result;
}

Value* Builder::vecBuild(const std::vector<Value*>& elems)
{
    if(elems.empty() || !check(elems[0], "vec_build"))
    {
        fail("vec_build: needs at least one element");
        return poison(Type::vectorTy(Scalar::F32, 1));
    }
    if(elems.size() > kMaxLanes)
    {
        fail("vec_build: at most " + std::to_string(kMaxLanes) + " elements, got "
             + std::to_string(elems.size()));
        return poison(Type::vectorTy(elems[0]->type.scalar, kMaxLanes));
    }
    for(Value* e : elems)
        if(!check(e, "vec_build") || e->type != elems[0]->type || !e->type.isScalar())
        {
            fail("vec_build: elements must be scalars of one type");
            return poison(
                Type::vectorTy(elems[0]->type.scalar, static_cast<uint32_t>(elems.size())));
        }
    Op* op = newOp(OpKind::VecBuild);
    op->operands = elems;
    op->result
        = newValue(Type::vectorTy(elems[0]->type.scalar, static_cast<uint32_t>(elems.size())));
    return op->result;
}

Value* Builder::threadId(int dim)
{
    Type t = Type::scalarTy(Scalar::I32);
    if(!ok())
        return poison(t);
    if(dim < 0 || dim > 2)
    {
        fail("thread_id: dim must be 0..2");
        return poison(t);
    }
    Op* op = newOp(OpKind::ThreadId);
    op->intAttr = dim;
    op->result = newValue(t);
    return op->result;
}

Value* Builder::blockId(int dim)
{
    Type t = Type::scalarTy(Scalar::I32);
    if(!ok())
        return poison(t);
    if(dim < 0 || dim > 2)
    {
        fail("block_id: dim must be 0..2");
        return poison(t);
    }
    Op* op = newOp(OpKind::BlockId);
    op->intAttr = dim;
    op->result = newValue(t);
    return op->result;
}

void Builder::barrier(bool ldsOnly)
{
    if(ok())
        newOp(OpKind::Barrier)->intAttr = ldsOnly ? 1 : 0;
}

void Builder::waveBarrier()
{
    if(ok())
        newOp(OpKind::Barrier)->intAttr = 2;
}

Value* Builder::intrinsic(const std::string& name,
                          Type result,
                          const std::vector<Value*>& args,
                          bool structResult)
{
    if(!ok())
        return poison(result);
    if(name.rfind("llvm.", 0) != 0)
    {
        fail("intrinsic: name must start with 'llvm.' (got '" + name + "')");
        return poison(result);
    }
    for(Value* a : args)
        if(!check(a, "intrinsic"))
            return poison(result);
    if(structResult && !result.isVector())
    {
        fail("intrinsic: a struct result needs at least two fields of one scalar type");
        return poison(result);
    }
    Op* op = newOp(OpKind::Intrinsic);
    op->strAttr = name;
    op->operands = args;
    op->intAttr = structResult ? 1 : 0;
    if(!result.isVoid())
        op->result = newValue(result);
    return op->result;
}

Value* Builder::beginFor(Value* lo,
                         Value* hi,
                         Value* step,
                         const std::vector<Value*>& inits,
                         std::vector<Value*>* carried)
{
    Type i32 = Type::scalarTy(Scalar::I32);
    auto poisonCarried = [&] {
        if(carried)
            for(Value* x : inits)
                carried->push_back(poison(x ? x->type : i32));
    };
    if(!check(lo, "for") || !check(hi, "for") || !check(step, "for"))
    {
        poisonCarried();
        return poison(i32);
    }
    if(lo->type != hi->type || lo->type != step->type || !lo->type.isScalar()
       || !lo->type.isIntElem())
    {
        fail("for: lo/hi/step must share one integer type");
        poisonCarried();
        return poison(i32);
    }
    for(size_t i = 0; i < inits.size(); ++i)
    {
        if(!check(inits[i], "for: iter_args init"))
        {
            poisonCarried();
            return poison(i32);
        }
        if(inits[i]->type.isVoid())
        {
            fail("for: iter_args init #" + std::to_string(i + 1) + " has no value (void)");
            poisonCarried();
            return poison(i32);
        }
    }
    Op* op = newOp(OpKind::For);
    op->operands = {lo, hi, step};
    op->operands.insert(op->operands.end(), inits.begin(), inits.end());
    op->regions.push_back(std::make_unique<Region>());
    Region* body = op->regions[0].get();
    body->parent = stack_.back();
    stack_.push_back(body);
    openKinds_.push_back(OpKind::For);
    forOps_.push_back(op);
    body->arg = newValue(lo->type, "i");
    for(Value* x : inits)
    {
        body->iterArgs.push_back(newValue(x->type, x->hint.empty() ? "carry" : x->hint));
        if(carried)
            carried->push_back(body->iterArgs.back());
    }
    return body->arg;
}

void Builder::endFor()
{
    if(!ok())
        return;
    if(openKinds_.empty() || openKinds_.back() != OpKind::For)
    {
        fail("end_for without a matching for");
        return;
    }
    if(!forOps_.back()->regions[0]->iterArgs.empty())
    {
        Op* f = forOps_.back();
        fail((f->loc.empty() ? "" : f->loc + ": ") + std::string("for: the loop carries ")
             + std::to_string(f->regions[0]->iterArgs.size())
             + " value(s) (iter_args) but its body yields none");
        return;
    }
    openKinds_.pop_back();
    stack_.pop_back();
    forOps_.pop_back();
}

std::vector<Value*> Builder::endFor(const std::vector<Value*>& yields)
{
    std::vector<Value*> out;
    Op* f = (!openKinds_.empty() && openKinds_.back() == OpKind::For) ? forOps_.back() : nullptr;
    auto poisonAll = [&] {
        if(f)
            for(Value* a : f->regions[0]->iterArgs)
                out.push_back(poison(a->type));
        return out;
    };
    if(!ok())
        return poisonAll();
    if(!f)
    {
        fail("end_for without a matching for");
        return out;
    }
    const std::vector<Value*>& carried = f->regions[0]->iterArgs;
    // Diagnostics name no location here: the front end adds the loop's line (and the body's lines).
    if(yields.size() != carried.size())
    {
        fail("for: the body returns " + std::to_string(yields.size())
             + " value(s) but the loop carries " + std::to_string(carried.size())
             + " (one per iter_args init, in order)");
        return poisonAll();
    }
    for(size_t i = 0; i < yields.size(); ++i)
    {
        if(!check(yields[i], "for: yielded value"))
            return poisonAll();
        if(yields[i]->type != carried[i]->type)
        {
            fail("for: carried value #" + std::to_string(i + 1) + " is " + carried[i]->type.str()
                 + " (its init's type) but the body returns " + yields[i]->type.str()
                 + (yields[i]->loc.empty() ? "" : " (built at " + yields[i]->loc + ")"));
            return poisonAll();
        }
    }
    Op* y = newOp(OpKind::Yield);
    y->operands = yields;
    openKinds_.pop_back();
    stack_.pop_back();
    forOps_.pop_back();
    for(Value* a : carried)
    {
        Value* r = newValue(a->type, a->hint);
        f->results.push_back(r);
        out.push_back(r);
    }
    return out;
}

void Builder::beginIf(Value* cond)
{
    if(!check(cond, "if"))
        return;
    if(cond->type != Type::scalarTy(Scalar::I1))
    {
        fail("if: condition must be i1, got " + cond->type.str());
        return;
    }
    Op* op = newOp(OpKind::If);
    op->operands = {cond};
    op->regions.push_back(std::make_unique<Region>());
    op->regions[0]->parent = stack_.back();
    stack_.push_back(op->regions[0].get());
    openKinds_.push_back(OpKind::If);
    ifOps_.push_back(op);
}

void Builder::beginElse()
{
    if(!ok())
        return;
    if(openKinds_.empty() || openKinds_.back() != OpKind::If)
    {
        fail("else without a matching if");
        return;
    }
    stack_.pop_back();
    Op* ifOp = ifOps_.back();
    if(ifOp->regions.size() != 1)
    {
        fail("else: the if already has an else body");
        return;
    }
    ifOp->regions.push_back(std::make_unique<Region>());
    ifOp->regions[1]->parent = stack_.back();
    stack_.push_back(ifOp->regions[1].get());
}

void Builder::endIf()
{
    if(!ok())
        return;
    if(openKinds_.empty() || openKinds_.back() != OpKind::If)
    {
        fail("end_if without a matching if");
        return;
    }
    openKinds_.pop_back();
    stack_.pop_back();
    ifOps_.pop_back();
}

std::vector<Value*> Builder::endIf(const std::vector<Value*>& thenYields,
                                   const std::vector<Value*>& elseYields)
{
    std::vector<Value*> out;
    Op* ifOp = (!openKinds_.empty() && openKinds_.back() == OpKind::If) ? ifOps_.back() : nullptr;
    auto poisonAll = [&] {
        for(Value* t : thenYields)
            out.push_back(poison(t ? t->type : Type::scalarTy(Scalar::I32)));
        return out;
    };
    if(!ok())
        return poisonAll();
    if(!ifOp)
    {
        fail("end_if without a matching if");
        return out;
    }
    if(ifOp->regions.size() != 2)
    {
        fail("if: the then body returns " + std::to_string(thenYields.size())
             + " value(s) but the if has no else body (an if with results takes one value from "
               "each body)");
        return poisonAll();
    }
    if(thenYields.size() != elseYields.size())
    {
        fail("if: the then body returns " + std::to_string(thenYields.size())
             + " value(s) but the else body " + std::to_string(elseYields.size())
             + " (one value per result from each body, in order)");
        return poisonAll();
    }
    auto at = [](const Value* v) {
        return v->loc.empty() ? std::string() : " (built at " + v->loc + ")";
    };
    for(size_t i = 0; i < thenYields.size(); ++i)
    {
        if(!check(thenYields[i], "if: then value") || !check(elseYields[i], "if: else value"))
            return poisonAll();
        if(thenYields[i]->type.isVoid())
        {
            fail("if: result #" + std::to_string(i + 1) + " has no value (void)");
            return poisonAll();
        }
        if(thenYields[i]->type != elseYields[i]->type)
        {
            fail("if: result #" + std::to_string(i + 1) + " is " + thenYields[i]->type.str()
                 + " in the then body" + at(thenYields[i]) + " but " + elseYields[i]->type.str()
                 + " in the else body" + at(elseYields[i]));
            return poisonAll();
        }
    }
    // The else body is open: its Yield goes there; the then body's Yield is appended to the closed then
    // region (it is that region's last op, as the verifier requires).
    newOp(OpKind::Yield)->operands = elseYields;
    Op* ty = newOp(OpKind::Yield, false);
    ty->operands = thenYields;
    ifOp->regions[0]->ops.push_back(ty);
    openKinds_.pop_back();
    stack_.pop_back();
    ifOps_.pop_back();
    for(Value* t : thenYields)
    {
        Value* r = newValue(t->type, t->hint);
        ifOp->results.push_back(r);
        out.push_back(r);
    }
    return out;
}

void Builder::ret()
{
    if(ok() && currentFunc() != kFuncKernel)
        fail("ret: jitkc.ret ends the kernel; a device function returns its results from its body");
    else if(ok())
        newOp(OpKind::Return);
}

bool Builder::straightLineSince(size_t mark) const
{
    const Region* r = stack_.back();
    for(size_t i = mark; i < r->ops.size(); ++i)
        if(!r->ops[i]->regions.empty() || r->ops[i]->kind == OpKind::Return)
            return false;
    return true;
}

std::vector<Value*> Builder::beginFunc(const std::string& name,
                                       const std::vector<Type>& params,
                                       const std::vector<Type>& results,
                                       bool alwaysInline)
{
    std::vector<Value*> out;
    auto poisonAll = [&] {
        for(const Type& t : params)
            out.push_back(poison(t));
        return out;
    };
    if(!ok())
        return poisonAll();
    if(!identifier(name, 64))
    {
        fail("func: name '" + name
             + "' must be an identifier (a letter, then letters, digits or _; at most 64)");
        return poisonAll();
    }
    for(const auto& f : k_.funcs)
        if(f->name == name)
        {
            fail("func: the kernel already has a device function named '" + name + "'");
            return poisonAll();
        }
    if(params.size() > 64 || results.size() > 16)
    {
        fail("func '" + name + "': at most 64 parameters and 16 results");
        return poisonAll();
    }
    for(const Type& t : params)
        if(t.isVoid())
        {
            fail("func '" + name + "': a parameter cannot be void");
            return poisonAll();
        }
    for(const Type& t : results)
        if(t.isVoid())
        {
            fail("func '" + name + "': a result cannot be void (no results = an empty list)");
            return poisonAll();
        }
    auto f = std::make_unique<Function>();
    f->name = name;
    f->results = results;
    f->alwaysInline = alwaysInline;
    k_.funcs.push_back(std::move(f));
    Function* fn = k_.funcs.back().get();
    funcStack_.push_back(static_cast<int32_t>(k_.funcs.size() - 1));
    stack_.push_back(&fn->body);
    openKinds_.push_back(OpKind::FuncRet);
    for(const Type& t : params)
    {
        fn->params.push_back(newValue(t, "arg"));
        out.push_back(fn->params.back());
    }
    return out;
}

int Builder::endFunc(const std::vector<Value*>& results)
{
    if(openKinds_.empty() || openKinds_.back() != OpKind::FuncRet)
    {
        fail("end_func without a matching func");
        return -1;
    }
    const int32_t idx = funcStack_.back();
    Function& fn = *k_.funcs[idx];
    if(ok())
    {
        if(results.size() != fn.results.size())
            fail("func '" + fn.name + "': the body returns " + std::to_string(results.size())
                 + " value(s), the function declares " + std::to_string(fn.results.size())
                 + " result(s)");
        for(size_t i = 0; ok() && i < results.size(); ++i)
            if(check(results[i], "func: result") && results[i]->type != fn.results[i])
                fail("func '" + fn.name + "': result #" + std::to_string(i + 1) + " is declared "
                     + fn.results[i].str() + " but the body returns " + results[i]->type.str()
                     + (results[i]->loc.empty() ? "" : " (built at " + results[i]->loc + ")"));
        if(ok())
            newOp(OpKind::FuncRet)->operands = results;
    }
    openKinds_.pop_back();
    stack_.pop_back();
    funcStack_.pop_back();
    return idx;
}

std::vector<Value*> Builder::call(int func, const std::vector<Value*>& args)
{
    std::vector<Value*> out;
    if(func < 0 || static_cast<size_t>(func) >= k_.funcs.size())
    {
        fail("call: no such device function");
        return out;
    }
    const Function& fn = *k_.funcs[func];
    auto poisonAll = [&] {
        for(const Type& t : fn.results)
            out.push_back(poison(t));
        return out;
    };
    if(!ok())
        return poisonAll();
    for(int32_t open : funcStack_)
        if(open == func)
        {
            fail("call: device function '" + fn.name
                 + "' calls itself (recursion is not supported)");
            return poisonAll();
        }
    if(args.size() != fn.params.size())
    {
        fail("call '" + fn.name + "': " + std::to_string(args.size())
             + " argument(s), the function takes " + std::to_string(fn.params.size()));
        return poisonAll();
    }
    for(size_t i = 0; i < args.size(); ++i)
    {
        if(!check(args[i], "call: argument"))
            return poisonAll();
        if(args[i]->type != fn.params[i]->type)
        {
            fail("call '" + fn.name + "': argument #" + std::to_string(i + 1) + " is "
                 + args[i]->type.str() + ", the parameter is " + fn.params[i]->type.str());
            return poisonAll();
        }
    }
    Op* op = newOp(OpKind::Call);
    op->operands = args;
    op->intAttr = func;
    if(fn.results.size() == 1)
    {
        op->result = newValue(fn.results[0]);
        out.push_back(op->result);
    }
    else
        for(const Type& t : fn.results)
        {
            op->results.push_back(newValue(t));
            out.push_back(op->results.back());
        }
    return out;
}

void Builder::setWorkgroupSize(uint32_t x, uint32_t y, uint32_t z)
{
    k_.workgroupSize[0] = x;
    k_.workgroupSize[1] = y;
    k_.workgroupSize[2] = z;
}

// ---------------------------------------------------------------- printer

static std::string vname(const Value* v)
{
    if(!v)
        return "%<null>";
    std::string s = "%" + std::to_string(v->id);
    if(!v->hint.empty())
        s += "." + v->hint;
    return s;
}

static void
    printOps(std::ostringstream& os, const std::vector<Op*>& ops, int indent, const Kernel& k);
static void printRegion(std::ostringstream& os, const Region& r, int indent, const Kernel& k)
{
    printOps(os, r.ops, indent, k);
}

static void
    printOps(std::ostringstream& os, const std::vector<Op*>& ops, int indent, const Kernel& k)
{
    std::string pad(indent * 2, ' ');
    for(const Op* op : ops)
    {
        os << pad;
        if(op->result)
            os << vname(op->result) << " : " << op->result->type.str() << " = ";
        for(size_t i = 0; i < op->results.size(); ++i)
            os << vname(op->results[i]) << " : " << op->results[i]->type.str()
               << (i + 1 < op->results.size() ? ", " : " = ");
        os << (op->isUnsigned ? "u" : "") << opName(op->kind);
        if(op->kind == OpKind::Cmp)
            os << "." << predName(op->intAttr);
        if(op->kind == OpKind::Gep)
            os << " " << op->strAttr << ",";
        if(op->kind == OpKind::Call && op->intAttr >= 0
           && static_cast<size_t>(op->intAttr) < k.funcs.size())
            os << " @" << k.funcs[op->intAttr]->name;
        if(op->kind == OpKind::Intrinsic)
            os << " " << op->strAttr << (op->intAttr == 1 ? " {struct}" : "");
        for(size_t i = 0; i < op->operands.size(); ++i)
            os << (i == 0 ? " " : ", ") << vname(op->operands[i]);
        if(op->kind == OpKind::ConstInt)
            os << " " << op->intAttr;
        if(op->kind == OpKind::ConstFloat)
            os << " " << op->floatAttr;
        if(op->kind == OpKind::ThreadId || op->kind == OpKind::BlockId
           || op->kind == OpKind::VecExtract || op->kind == OpKind::VecInsert
           || op->kind == OpKind::LdsAlloc)
            os << " [" << op->intAttr << "]";
        // An explicitly named LDS array (unnamed ones are named by allocation order at emission).
        if(op->kind == OpKind::LdsAlloc && !op->strAttr.empty()
           && !std::isdigit(static_cast<unsigned char>(op->strAttr[0])))
            os << " @" << op->strAttr;
        if(op->hasRange)
            os << " !range(" << op->rangeLo << ".." << op->rangeHi << ")";
        if(op->kind == OpKind::Barrier && op->intAttr == 1)
            os << " lds";
        if(op->kind == OpKind::Barrier && op->intAttr == 2)
            os << " wave";
        if(op->align)
            os << " align " << op->align;
        if(op->kind == OpKind::AtomicRmw)
            os << " " << rmwName(static_cast<RmwOp>(op->intAttr));
        if(op->mem.ordering != Ordering::NotAtomic)
        {
            os << " " << orderingName(op->mem.ordering);
            if(op->kind == OpKind::AtomicCas)
                os << "/" << orderingName(op->mem.failOrdering) << (op->mem.weak ? " weak" : "");
            os << " " << scopeName(op->mem.scope);
        }
        static constexpr const char* kMemMdNames[] = {"no_fine_grained",
                                                      "no_remote",
                                                      "ignore_denormal",
                                                      "invariant_load",
                                                      "last_use",
                                                      "nontemporal"};
        for(int b = 0; b < 6; ++b)
            if(op->mem.md & (1 << b))
                os << " !" << kMemMdNames[b];
        if(op->kind == OpKind::Shuffle)
            os << " [" << op->strAttr << "]";
        if(op->kind == OpKind::Cast && op->intAttr == 1)
            os << " trunc";
        for(uint32_t sc : op->aliasScopes)
            os << " !alias.scope(" << sc << ")";
        for(uint32_t sc : op->noalias)
            os << " !noalias(" << sc << ")";
        if(op->kind == OpKind::InlineAsm)
            os << " \"" << op->strAttr << "\", \"" << op->strAttr2 << "\""
               << (op->intAttr & 1 ? " sideeffect" : "");
        if(op->kind == OpKind::For)
        {
            os << " -> " << vname(op->regions[0]->arg);
            for(const Value* c : op->regions[0]->iterArgs)
                os << ", " << vname(c);
            os << " {\n";
            printRegion(os, *op->regions[0], indent + 1, k);
            os << pad << "}";
        }
        else if(op->kind == OpKind::Repeat)
        {
            os << " {\n";
            printRegion(os, *op->regions[0], indent + 1, k);
            os << pad << "}";
        }
        else if(op->kind == OpKind::If)
        {
            os << " {\n";
            printRegion(os, *op->regions[0], indent + 1, k);
            os << pad << "}";
            if(op->regions.size() > 1)
            {
                os << " else {\n";
                printRegion(os, *op->regions[1], indent + 1, k);
                os << pad << "}";
            }
        }
        os << "\n";
    }
}

std::string print(const Kernel& k)
{
    std::ostringstream os;
    os << "bir.v0 kernel @" << k.name << " workgroup(" << k.workgroupSize[0] << ","
       << k.workgroupSize[1] << "," << k.workgroupSize[2] << ")\n";
    for(const auto& [key, val] : k.fnAttrs)
        os << "  attr \"" << key << "\" = \"" << val << "\"\n";
    for(const Param& p : k.params)
    {
        if(p.isStruct())
        {
            os << "  param " << p.name << " : struct {";
            for(size_t i = 0; i < p.fields.size(); ++i)
                os << (i ? ", " : " ") << vname(p.fields[i].value) << " : "
                   << p.fields[i].type.str();
            os << " }\n";
            continue;
        }
        os << "  param " << vname(p.value) << " : " << p.type.str();
        if(p.attrs.noalias)
            os << " noalias";
        if(p.attrs.readonly)
            os << " readonly";
        if(p.attrs.writeonly)
            os << " writeonly";
        if(p.attrs.align)
            os << " align " << p.attrs.align;
        os << "\n";
    }
    os << "{\n";
    printOps(os, k.consts, 1, k); // interned constants, visible everywhere
    printRegion(os, k.body, 1, k);
    os << "}\n";
    for(const auto& f : k.funcs)
    {
        os << "func @" << f->name << "(";
        for(size_t i = 0; i < f->params.size(); ++i)
            os << (i ? ", " : "") << vname(f->params[i]) << " : " << f->params[i]->type.str();
        os << ") -> (";
        for(size_t i = 0; i < f->results.size(); ++i)
            os << (i ? ", " : "") << f->results[i].str();
        os << ")" << (f->alwaysInline ? " alwaysinline" : " noinline") << " {\n";
        printRegion(os, f->body, 1, k);
        os << "}\n";
    }
    return os.str();
}

// ---------------------------------------------------------------- verifier

static bool visibleIn(const Value* v, const Region* use)
{
    if(v->scope == nullptr)
        return true;
    for(const Region* r = use; r != nullptr; r = r->parent)
        if(r == v->scope)
            return true;
    return false;
}

static std::string verifyRegion(const Region& r, const Kernel& k, int32_t owner)
{
    for(const Op* op : r.ops)
    {
        for(const Value* v : op->operands)
        {
            if(v->func != kFuncGlobal && v->func != owner)
            {
                std::string at = op->loc.empty() ? "" : op->loc + ": ";
                std::string def = v->loc.empty() ? "" : " (defined at " + v->loc + ")";
                auto where = [&](int32_t f) {
                    return f == kFuncKernel
                               ? std::string("the kernel")
                               : "device function '"
                                     + (f >= 0 && static_cast<size_t>(f) < k.funcs.size()
                                            ? k.funcs[f]->name
                                            : "?")
                                     + "'";
                };
                return at + "value " + vname(v) + def + " belongs to " + where(v->func)
                       + " but is used by '" + opName(op->kind) + "' in " + where(owner)
                       + "; pass it as a parameter (device functions see only their parameters and "
                         "LDS)";
            }
            if(!visibleIn(v, &r))
            {
                // Name both kernel lines: where the escaping value was built and where it is used.
                std::string at = op->loc.empty() ? "" : op->loc + ": ";
                std::string def = v->loc.empty() ? "" : " (defined at " + v->loc + ")";
                return at + "value " + vname(v) + def + " is used by '" + opName(op->kind)
                       + "' outside the if/for body that defined it; return it from the body (if "
                         "results, for iter_args) or carry it through a var";
            }
        }
        if(op->kind == OpKind::For)
        {
            const Region& body = *op->regions[0];
            const size_t n = body.iterArgs.size();
            const Op* last = body.ops.empty() ? nullptr : body.ops.back();
            const bool yields = last && last->kind == OpKind::Yield;
            if(op->operands.size() != 3 + n || op->results.size() != n || (n > 0) != yields
               || (yields && last->operands.size() != n))
                return (op->loc.empty() ? "" : op->loc + ": ")
                       + std::string("for: malformed iter_args");
            for(size_t i = 0; i < n; ++i)
                if(op->operands[3 + i]->type != body.iterArgs[i]->type
                   || op->results[i]->type != body.iterArgs[i]->type
                   || last->operands[i]->type != body.iterArgs[i]->type)
                    return (op->loc.empty() ? "" : op->loc + ": ")
                           + std::string("for: iter_args types differ");
        }
        if(op->kind == OpKind::If && !op->results.empty())
        {
            const size_t n = op->results.size();
            if(op->regions.size() != 2)
                return (op->loc.empty() ? "" : op->loc + ": ")
                       + std::string("if: results without an else body");
            for(const auto& reg : op->regions)
            {
                const Op* last = reg->ops.empty() ? nullptr : reg->ops.back();
                if(!last || last->kind != OpKind::Yield || last->operands.size() != n)
                    return (op->loc.empty() ? "" : op->loc + ": ")
                           + std::string("if: malformed results");
                for(size_t i = 0; i < n; ++i)
                    if(last->operands[i]->type != op->results[i]->type)
                        return (op->loc.empty() ? "" : op->loc + ": ")
                               + std::string("if: result types differ");
            }
        }
        if(op->kind == OpKind::Repeat)
        {
            const Region& body = *op->regions[0];
            const Op* last = body.ops.empty() ? nullptr : body.ops.back();
            if(!last || last->kind != OpKind::Yield || last->operands.size() != 1
               || last->operands[0]->type != Type::scalarTy(Scalar::I1))
                return (op->loc.empty() ? "" : op->loc + ": ")
                       + std::string("repeat: malformed body");
        }
        if(op->kind == OpKind::AtomicRmw || op->kind == OpKind::AtomicCas
           || op->kind == OpKind::Fence || op->kind == OpKind::Load || op->kind == OpKind::Store)
            if(auto e = checkMemAttrs(op->kind,
                                      op->mem,
                                      op->kind == OpKind::Store ? op->operands[1]->type
                                      : op->result              ? op->result->type
                                                                : Type::voidTy(),
                                      op->kind == OpKind::Load);
               !e.empty())
                return (op->loc.empty() ? "" : op->loc + ": ") + e;
        if(op->kind == OpKind::Yield && (r.ops.empty() || r.ops.back() != op))
            return (op->loc.empty() ? "" : op->loc + ": ")
                   + std::string("yield: must end a for, repeat or if body");
        if(op->kind == OpKind::FuncRet
           && (owner == kFuncKernel || r.parent != nullptr || r.ops.back() != op))
            return (op->loc.empty() ? "" : op->loc + ": ")
                   + std::string("func_ret: must end a device function body");
        if(op->kind == OpKind::Return && owner != kFuncKernel)
            return (op->loc.empty() ? "" : op->loc + ": ")
                   + std::string("return: not allowed in a device function");
        if(op->kind == OpKind::Call)
        {
            if(op->intAttr < 0 || static_cast<size_t>(op->intAttr) >= k.funcs.size()
               || op->intAttr == owner)
                return (op->loc.empty() ? "" : op->loc + ": ") + std::string("call: bad callee");
            const Function& fn = *k.funcs[op->intAttr];
            bool okSig = op->operands.size() == fn.params.size();
            for(size_t i = 0; okSig && i < fn.params.size(); ++i)
                okSig = op->operands[i]->type == fn.params[i]->type;
            if(!okSig
               || (fn.results.size() == 1 ? !op->result || op->result->type != fn.results[0]
                                          : op->results.size() != fn.results.size()))
                return (op->loc.empty() ? "" : op->loc + ": ")
                       + "call: does not match the signature of '" + fn.name + "'";
        }
        for(const auto& sub : op->regions)
            if(auto e = verifyRegion(*sub, k, owner); !e.empty())
                return e;
    }
    return {};
}

std::string verify(const Kernel& k)
{
    if(k.name.empty())
        return "kernel has no name";
    uint64_t wg = uint64_t(k.workgroupSize[0]) * k.workgroupSize[1] * k.workgroupSize[2];
    if(wg == 0 || wg > 1024 || k.workgroupSize[0] > 1024 || k.workgroupSize[1] > 1024
       || k.workgroupSize[2] > 1024)
        return "workgroup size must be in 1..1024 threads";
    if(auto e = verifyRegion(k.body, k, kFuncKernel); !e.empty())
        return e;
    for(size_t i = 0; i < k.funcs.size(); ++i)
    {
        const Function& f = *k.funcs[i];
        const Op* last = f.body.ops.empty() ? nullptr : f.body.ops.back();
        if(!last || last->kind != OpKind::FuncRet || last->operands.size() != f.results.size())
            return "device function '" + f.name + "' has no matching func_ret";
        if(auto e = verifyRegion(f.body, k, static_cast<int32_t>(i)); !e.empty())
            return e;
    }
    return {};
}

} // namespace jitkc::ir
