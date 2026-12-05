// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "core/fusion.h"

#include <nlohmann/json.hpp>

#include <functional>
#include <set>

namespace jitkc::fusion
{

using json = nlohmann::json;
using namespace jitkc::ir;

static std::string parseHooksJson(const std::string& descriptorJson, std::vector<HookDecl>& out);
static std::string
    parseRequestJson(const std::string& text, const std::vector<HookDecl>& hooks, Request& out);

// Wrong JSON types ("coords": [1], "rhs": {"param": 5}) are input errors with a diagnostic.
std::string parseHooks(const std::string& descriptorJson, std::vector<HookDecl>& out)
{
    try
    {
        return parseHooksJson(descriptorJson, out);
    }
    catch(const std::exception& e)
    {
        return std::string("descriptor: fusion: wrong value type: ") + e.what();
    }
}

std::string parseRequest(const std::string& text, const std::vector<HookDecl>& hooks, Request& out)
{
    try
    {
        return parseRequestJson(text, hooks, out);
    }
    catch(const std::exception& e)
    {
        return std::string("fusion request: wrong value type: ") + e.what();
    }
}

static std::string parseHooksJson(const std::string& descriptorJson, std::vector<HookDecl>& out)
{
    const json j = json::parse(descriptorJson, nullptr, false);
    if(j.is_discarded())
    {
        return "descriptor: invalid JSON";
    }
    const json f = j.value("fusion", json::object());
    for(const char* kind : {"prologues", "epilogues"})
    {
        const json list = f.value(kind, json::array());
        for(const json& h : list)
        {
            HookDecl d;
            d.prologue = std::string(kind) == "prologues";
            d.name = h.value("name", "");
            d.param = h.value("param", "");
            d.vectorAxis = h.value("vector_axis", "");
            for(const json& c : h.value("coords", json::array()))
            {
                d.coords.push_back(c.get<std::string>());
            }
            auto s = parseScalar(h.value("compute", "f32"));
            if(!s || (*s != Scalar::F32 && *s != Scalar::F16 && *s != Scalar::BF16))
            {
                return "fusion hook '" + d.name + "': compute must be f32, f16 or bf16";
            }
            d.compute = *s;
            if(d.name.empty())
            {
                return "fusion: every hook needs a name";
            }
            for(const HookDecl& o : out)
            {
                if(o.name == d.name)
                {
                    return "fusion: duplicate hook '" + d.name + "'";
                }
            }
            out.push_back(d);
        }
    }
    return {};
}

namespace
{

const std::set<std::string> UNARY
    = {"relu",     "neg",      "abs",     "exp",  "log",      "sqrt", "rsqrt",
       "recip",    "erf",      "sigmoid", "tanh", "silu",     "gelu", "gelu_tanh",
       "gelu_erf", "identity", "clamp",   "elu",  "softplus", "swish"};
const std::set<std::string> BINARY = {"add", "sub", "mul", "div", "min", "max"};
// Attributes each op takes (number or {"param": scalar}); "required" ones have no default.
const std::map<std::string, std::vector<std::string>> ATTRS = {{"relu", {"lo", "hi", "slope"}},
                                                               {"clamp", {"lo", "hi"}},
                                                               {"elu", {"alpha"}},
                                                               {"softplus", {"beta"}},
                                                               {"swish", {"beta"}}};

struct ParamInfo
{
    bool pointer = false;
    bool integer = false;
};

// A number or {"param": <by-value fusion param>}.
std::string parseValue(const json& v,
                       const std::map<std::string, ParamInfo>& extra,
                       const std::string& what,
                       Operand& out)
{
    if(v.is_number())
    {
        out.kind = Operand::Kind::CONSTANT;
        out.constant = v.get<double>();
        return {};
    }
    if(v.is_object() && v.contains("param") && v["param"].is_string() && !v.contains("index"))
    {
        out.param = v["param"].get<std::string>();
        const auto it = extra.find(out.param);
        if(it == extra.end())
        {
            return "fusion request: " + what + " uses undeclared param '" + out.param + "'";
        }
        if(it->second.pointer)
        {
            return "fusion request: " + what + " param '" + out.param
                   + "' is a pointer; a value needs a by-value param";
        }
        out.kind = Operand::Kind::SCALAR;
        return {};
    }
    return "fusion request: " + what + " must be a number or {\"param\": name}";
}

} // namespace

static std::string
    parseRequestJson(const std::string& text, const std::vector<HookDecl>& hooks, Request& out)
{
    const json j = json::parse(text, nullptr, false);
    if(j.is_discarded())
    {
        return "fusion request: invalid JSON";
    }
    if(!j.is_object())
    {
        return "fusion request: must be a JSON object";
    }
    if(j.value("schema", "") != "jitkc.fusion/v0")
    {
        return "fusion request: schema must be jitkc.fusion/v0";
    }
    std::map<std::string, ParamInfo> extra;
    for(const json& p : j.value("params", json::array()))
    {
        ExtraParam ep;
        ep.name = p.value("name", "");
        ep.type = p.value("type", "");
        ep.attrs.readonly = p.value("readonly", true);
        ep.attrs.noalias = p.value("noalias", false);
        auto t = parseType(ep.type);
        if(ep.name.empty() || !t)
        {
            return "fusion request: param needs a name and a valid type";
        }
        // Fusion params are tensors in global memory or by-value scalars.
        if(t->isVoid() || t->isVector()
           || (t->isPointer() && t->space != Space::GLOBAL && t->space != Space::CONSTANT))
        {
            return "fusion request: param '" + ep.name + "' type " + ep.type
                   + " is not supported (use a scalar or ptr<T,global>/ptr<T,constant>)";
        }
        if(extra.contains(ep.name))
        {
            return "fusion request: duplicate param '" + ep.name + "'";
        }
        extra[ep.name] = {.pointer = t->isPointer(), .integer = !t->isPointer() && t->isIntElem()};
        out.params.push_back(ep);
    }
    json hj = j.value("hooks", json::object());
    for(auto& [name, chain] : hj.items())
    {
        const HookDecl* decl = nullptr;
        for(const HookDecl& h : hooks)
        {
            if(h.name == name)
            {
                decl = &h;
            }
        }
        if(decl == nullptr)
        {
            return "fusion request: kernel has no hook '" + name + "'";
        }
        if(!chain.is_array())
        {
            return "fusion request: hook '" + name + "' needs an array of ops";
        }
        std::vector<FusedOp> ops;
        for(const json& o : chain)
        {
            FusedOp f;
            f.op = o.value("op", "");
            if(BINARY.contains(f.op))
            {
                f.reverse = o.value("reverse", false);
                json r = o.value("rhs", json());
                if(r.is_object() && r.contains("index"))
                {
                    // Tensor operand: element sum(coord_i * stride_i) of a pointer param.
                    f.rhs.param = r.value("param", "");
                    const auto it = extra.find(f.rhs.param);
                    if(it == extra.end())
                    {
                        return "fusion request: op '" + f.op + "' uses undeclared param '"
                               + f.rhs.param + "'";
                    }
                    if(!it->second.pointer)
                    {
                        return "fusion request: tensor operand '" + f.rhs.param
                               + "' needs a pointer param";
                    }
                    const json idx = r["index"];
                    if(!idx.is_array())
                    {
                        return "fusion request: index must be an array of hook coordinates";
                    }
                    f.rhs.kind = Operand::Kind::TENSOR;
                    for(const json& c : idx)
                    {
                        if(!c.is_string())
                        {
                            return "fusion request: index entries are hook coordinate names";
                        }
                        const std::string cn = c.get<std::string>();
                        bool known = false;
                        for(const std::string& hc : decl->coords)
                        {
                            known |= hc == cn;
                        }
                        if(!known)
                        {
                            return std::string("fusion request: hook '")
                                .append(name)
                                .append("' has no coordinate '")
                                .append(cn)
                                .append("'");
                        }
                        f.rhs.index.push_back(cn);
                    }
                    if(r.contains("strides"))
                    {
                        const json st = r["strides"];
                        if(!st.is_array() || st.size() != idx.size())
                        {
                            return "fusion request: strides needs one entry per index coordinate";
                        }
                        for(const json& e : st)
                        {
                            Stride sd;
                            if(e.is_number_integer())
                            {
                                sd.constant = e.get<int64_t>();
                            }
                            else if(e.is_string())
                            {
                                sd.param = e.get<std::string>();
                                // Descriptor params are checked at code generation; fusion params here.
                                const auto pit = extra.find(sd.param);
                                if(pit != extra.end() && !pit->second.integer)
                                {
                                    return "fusion request: stride param '" + sd.param
                                           + "' must be an integer by-value param";
                                }
                            }
                            else
                            {
                                return "fusion request: a stride is an integer or an integer param "
                                       "name";
                            }
                            f.rhs.strides.push_back(sd);
                        }
                    }
                    else if(f.rhs.index.size() <= 1)
                    {
                        f.rhs.strides.assign(f.rhs.index.size(), Stride{});
                    }
                    else
                    {
                        return "fusion request: a tensor operand indexed by several coordinates "
                               "needs strides";
                    }
                }
                else if(const auto e = parseValue(r, extra, "op '" + f.op + "' rhs", f.rhs);
                        !e.empty())
                {
                    return e + " (or {param, index[, strides]} for a tensor)";
                }
            }
            else if(UNARY.contains(f.op))
            {
                const auto ait = ATTRS.find(f.op);
                for(auto& [key, val] : o.items())
                {
                    if(key == "op")
                    {
                        continue;
                    }
                    bool known = false;
                    if(ait != ATTRS.end())
                    {
                        for(const std::string& a : ait->second)
                        {
                            known |= a == key;
                        }
                    }
                    if(!known)
                    {
                        return "fusion request: op '" + f.op + "' has no attribute '" + key + "'";
                    }
                    Operand v;
                    if(auto e
                       = parseValue(val, extra, "op '" + f.op + "' attribute '" + key + "'", v);
                       !e.empty())
                    {
                        return e;
                    }
                    f.attrs[key] = v;
                }
                if(f.op == "clamp" && ((!f.attrs.contains("lo")) || (!f.attrs.contains("hi"))))
                {
                    return "fusion request: clamp needs lo and hi";
                }
            }
            else
            {
                return "fusion request: unknown op '" + f.op + "'";
            }
            ops.push_back(f);
        }
        out.hooks[name] = ops;
    }
    out.canonical = j.dump();
    return {};
}

namespace
{

// erf(x), Abramowitz & Stegun 7.1.26: |error| <= 1.5e-7 over all x (below f32 rounding of values
// near 1). Uses one exp and one division; the sign is restored with a select.
Value* erfApprox(Builder& b, Value* x, const std::function<Value*(double)>& c)
{
    Value* ax = b.unary(OpKind::ABS, x);
    Value* t = b.binary(OpKind::DIV, c(1.0), b.fma(c(0.3275911), ax, c(1.0)));
    Value* poly = c(1.061405429);
    poly = b.fma(poly, t, c(-1.453152027));
    poly = b.fma(poly, t, c(1.421413741));
    poly = b.fma(poly, t, c(-0.284496736));
    poly = b.fma(poly, t, c(0.254829592));
    poly = b.binary(OpKind::MUL, poly, t);
    Value* e = b.unary(OpKind::EXP, b.unary(OpKind::NEG, b.binary(OpKind::MUL, ax, ax)));
    Value* r = b.binary(OpKind::SUB, c(1.0), b.binary(OpKind::MUL, poly, e));
    return b.select(b.cmp(CmpPred::LT, x, c(0.0)), b.unary(OpKind::NEG, r), r);
}

// Lane-axis use of a tensor operand: how its element offset moves when the hook's vector_axis
// coordinate advances by one (one vector lane).
enum class AxisUse
{
    NONE, // lane-invariant: one scalar load, splat
    UNIT, // stride 1: lanes are contiguous, one vector load
    OTHER // any other stride (non-unit constant or a runtime param): per-lane gather
};

AxisUse axisUse(const Operand& o, const std::string& axis)
{
    int64_t total = 0;
    for(size_t i = 0; i < o.index.size(); ++i)
    {
        if(o.index[i] != axis)
        {
            continue;
        }
        if(!o.strides[i].param.empty())
        {
            return AxisUse::OTHER;
        }
        total += o.strides[i].constant;
    }
    if(total == 0)
    {
        return AxisUse::NONE;
    }
    return total == 1 ? AxisUse::UNIT : AxisUse::OTHER;
}

// The fused chain on x: a scalar, or a vector whose lane l sits at hook.vectorAxis + l. Vector
// values run every op as a vector op; tensor operands load as one vector (stride 1 along the
// vector axis), one scalar + splat (lane-invariant), or a per-lane gather (anything else).
// valid (null, i1, or vec<i1, lanes>) guards operand addresses: invalid positions read element 0.
Value* chain(Builder& b,
             const HookDecl& hook,
             const std::vector<FusedOp>& ops,
             const std::map<std::string, Value*>& params,
             Value* x,
             const std::map<std::string, Value*>& coords,
             Value* valid,
             std::string& err)
{
    const uint32_t lanes = x->type.isVector() ? x->type.lanes : 1;
    Type cs = Type::scalarTy(hook.compute);
    Type ct = lanes > 1 ? Type::vectorTy(hook.compute, lanes) : cs;
    std::function<Value*(double)> c = [&](double d) { return b.constFloat(ct, d); };
    auto sigmoid = [&](Value* v) {
        return b.binary(
            OpKind::DIV,
            c(1.0),
            b.binary(OpKind::ADD, c(1.0), b.unary(OpKind::EXP, b.unary(OpKind::NEG, v))));
    };
    const auto tanhOf = [&](Value* v) {
        return b.binary(OpKind::SUB,
                        b.binary(OpKind::MUL, c(2.0), sigmoid(b.binary(OpKind::MUL, c(2.0), v))),
                        c(1.0));
    };
    auto param = [&](const std::string& name) -> Value* {
        const auto pit = params.find(name);
        if(pit == params.end())
        {
            err = "fusion: param '" + name + "' missing from kernel";
            return nullptr;
        }
        return pit->second;
    };
    // A scalar in the compute type, splatted to the chain's lanes.
    auto widen = [&](Value* s) {
        s = s->type == cs ? s : b.cast(s, cs);
        return lanes > 1 ? b.vecSplat(s, lanes) : s;
    };
    // A CONSTANT or SCALAR operand in the compute type.
    auto value = [&](const Operand& o) -> Value* {
        if(o.kind == Operand::Kind::CONSTANT)
        {
            return c(o.constant);
        }
        Value* p = param(o.param);
        if(!p)
        {
            return c(0.0);
        }
        return widen(p);
    };
    const auto attr = [&](const FusedOp& f, const char* name, double dflt) -> Value* {
        const auto it = f.attrs.find(name);
        return it == f.attrs.end() ? c(dflt) : value(it->second);
    };
    const auto isConst = [&](const FusedOp& f, const char* name, double v) {
        const auto it = f.attrs.find(name);
        return it == f.attrs.end()
                   ? true
                   : (it->second.kind == Operand::Kind::CONSTANT && it->second.constant == v);
    };
    // Element offset sum(coord_i * stride_i) of a tensor operand at the coordinates `coordMap`.
    auto offsetAt = [&](const Operand& o, const std::map<std::string, Value*>& coordMap) -> Value* {
        Value* off = nullptr;
        for(size_t i = 0; i < o.index.size(); ++i)
        {
            const auto cit = coordMap.find(o.index[i]);
            if(cit == coordMap.end())
            {
                err = "fusion: kernel did not pass coordinate '" + o.index[i] + "' at hook '"
                      + hook.name + "'";
                return nullptr;
            }
            Value* ci = cit->second;
            const Stride& sd = o.strides[i];
            Value* term = ci;
            if(!sd.param.empty())
            {
                Value* sp = param(sd.param);
                if(!sp)
                {
                    return nullptr;
                }
                if(!sp->type.isScalar() || !sp->type.isIntElem())
                {
                    err = "fusion: stride param '" + sd.param + "' is not an integer";
                    return nullptr;
                }
                term = b.binary(OpKind::MUL, ci, sp->type == ci->type ? sp : b.cast(sp, ci->type));
            }
            else if(sd.constant == 0)
            {
                continue;
            }
            else if(sd.constant != 1)
            {
                term = b.binary(OpKind::MUL, ci, b.constInt(ci->type, sd.constant));
            }
            off = off ? b.binary(OpKind::ADD,
                                 off,
                                 term->type == off->type ? term : b.cast(term, off->type))
                      : term;
        }
        return off ? off : b.constInt(Type::scalarTy(Scalar::I32), 0);
    };
    // Load `n` elements at off (n > 1: one vector load, element-aligned: the emitter cannot prove
    // more); out-of-bounds positions (ok false) read from element 0 instead of an unchecked address.
    auto loadAt = [&](Value* ptr, Value* off, Value* ok, uint32_t n) -> Value* {
        if(ok)
        {
            off = b.select(ok, off, b.constInt(off->type, 0));
        }
        const Type et = ptr->type.elementType();
        const Type rt = n > 1 ? Type::vectorTy(et.scalar, n) : et;
        Value* r = b.load(
            b.ptrAdd(ptr, off), rt, n > 1 ? std::max<uint32_t>(1, scalarBits(et.scalar) / 8) : 0);
        const Type want = n > 1 ? Type::vectorTy(hook.compute, n) : cs;
        return r->type == want ? r : b.cast(r, want);
    };
    // A tensor operand in the compute type, lanes wide.
    const auto tensor = [&](const Operand& o) -> Value* {
        Value* ptr = param(o.param);
        if(!ptr)
        {
            return nullptr;
        }
        if(lanes == 1)
        {
            Value* off = offsetAt(o, coords);
            return off ? loadAt(ptr, off, valid, 1) : nullptr;
        }
        const bool wholeValid = !valid || valid->type.isScalar(); // one predicate for every lane
        const AxisUse use = axisUse(o, hook.vectorAxis);
        if(wholeValid && use != AxisUse::OTHER)
        {
            Value* off = offsetAt(o, coords); // lane 0's offset
            if(!off)
            {
                return nullptr;
            }
            return use == AxisUse::UNIT ? loadAt(ptr, off, valid, lanes)
                                        : b.vecSplat(loadAt(ptr, off, valid, 1), lanes);
        }
        // Gather: lane l at vector_axis + l, each with its own predicate.
        std::vector<Value*> elems;
        Value* base = coords.at(hook.vectorAxis);
        for(uint32_t l = 0; l < lanes; ++l)
        {
            auto cl = coords;
            cl[hook.vectorAxis] = b.binary(OpKind::ADD, base, b.constInt(base->type, l));
            Value* off = offsetAt(o, cl);
            if(!off)
            {
                return nullptr;
            }
            elems.push_back(loadAt(ptr, off, wholeValid ? valid : b.vecExtract(valid, l), 1));
        }
        return b.vecBuild(elems);
    };
    for(const FusedOp& f : ops)
    {
        if(!err.empty())
        {
            return x;
        }
        if(f.op == "identity")
        {
            continue;
        }
        if(f.op == "relu")
        {
            // hipDNN/cuDNN relu: v <= lo -> slope * (v - lo) + lo; v >= hi -> hi; else v.
            Value* upper
                = (f.attrs.contains("hi")) ? b.binary(OpKind::MIN, x, attr(f, "hi", 0.0)) : x;
            if(isConst(f, "lo", 0.0) && isConst(f, "slope", 0.0))
            {
                x = b.binary(OpKind::MAX, upper, c(0.0));
            }
            else
            {
                Value* lo = attr(f, "lo", 0.0);
                Value* below = b.fma(attr(f, "slope", 0.0), b.binary(OpKind::SUB, x, lo), lo);
                x = b.select(b.cmp(CmpPred::LE, x, lo), below, upper);
            }
        }
        else if(f.op == "neg")
        {
            x = b.unary(OpKind::NEG, x);
        }
        else if(f.op == "abs")
        {
            x = b.unary(OpKind::ABS, x);
        }
        else if(f.op == "exp")
        {
            x = b.unary(OpKind::EXP, x);
        }
        else if(f.op == "log")
        {
            x = b.unary(OpKind::LOG, x);
        }
        else if(f.op == "sqrt")
        {
            x = b.unary(OpKind::SQRT, x);
        }
        else if(f.op == "rsqrt")
        {
            x = b.unary(OpKind::RSQRT, x);
        }
        else if(f.op == "recip")
        {
            x = b.binary(OpKind::DIV, c(1.0), x);
        }
        else if(f.op == "erf")
        {
            x = erfApprox(b, x, c);
        }
        else if(f.op == "sigmoid")
        {
            x = sigmoid(x);
        }
        else if(f.op == "silu")
        {
            x = b.binary(OpKind::MUL, x, sigmoid(x));
        }
        else if(f.op == "swish")
        {
            x = b.binary(OpKind::MUL, x, sigmoid(b.binary(OpKind::MUL, attr(f, "beta", 1.0), x)));
        }
        else if(f.op == "tanh")
        {
            x = tanhOf(x);
        }
        else if(f.op == "gelu" || f.op == "gelu_tanh")
        {
            // tanh approximation: 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
            Value* x3 = b.binary(OpKind::MUL, b.binary(OpKind::MUL, x, x), x);
            Value* in = b.binary(OpKind::MUL,
                                 c(0.7978845608028654),
                                 b.binary(OpKind::ADD, x, b.binary(OpKind::MUL, c(0.044715), x3)));
            x = b.binary(OpKind::MUL,
                         b.binary(OpKind::MUL, c(0.5), x),
                         b.binary(OpKind::ADD, c(1.0), tanhOf(in)));
        }
        else if(f.op == "gelu_erf")
        {
            // exact form 0.5 x (1 + erf(x / sqrt 2)), erf to 1.5e-7
            Value* e = erfApprox(b, b.binary(OpKind::MUL, x, c(0.7071067811865476)), c);
            x = b.binary(
                OpKind::MUL, b.binary(OpKind::MUL, c(0.5), x), b.binary(OpKind::ADD, c(1.0), e));
        }
        else if(f.op == "elu")
        {
            Value* neg = b.binary(OpKind::MUL,
                                  attr(f, "alpha", 1.0),
                                  b.binary(OpKind::SUB, b.unary(OpKind::EXP, x), c(1.0)));
            x = b.select(b.cmp(CmpPred::GT, x, c(0.0)), x, neg);
        }
        else if(f.op == "softplus")
        {
            // log(1 + e^(beta v)) / beta, as (max(bv, 0) + log(1 + e^-|bv|)) / beta: no overflow.
            Value* beta = attr(f, "beta", 1.0);
            Value* bv = b.binary(OpKind::MUL, beta, x);
            Value* tail = b.unary(
                OpKind::LOG,
                b.binary(OpKind::ADD,
                         c(1.0),
                         b.unary(OpKind::EXP, b.unary(OpKind::NEG, b.unary(OpKind::ABS, bv)))));
            x = b.binary(
                OpKind::DIV, b.binary(OpKind::ADD, b.binary(OpKind::MAX, bv, c(0.0)), tail), beta);
        }
        else if(f.op == "clamp")
        {
            x = b.binary(
                OpKind::MIN, b.binary(OpKind::MAX, x, attr(f, "lo", 0.0)), attr(f, "hi", 0.0));
        }
        else
        {
            Value* r = f.rhs.kind == Operand::Kind::TENSOR ? tensor(f.rhs) : value(f.rhs);
            if(r == nullptr)
            {
                return x;
            }
            static const std::map<std::string, OpKind> s_k = {{"add", OpKind::ADD},
                                                              {"sub", OpKind::SUB},
                                                              {"mul", OpKind::MUL},
                                                              {"div", OpKind::DIV},
                                                              {"min", OpKind::MIN},
                                                              {"max", OpKind::MAX}};
            x = f.reverse ? b.binary(s_k.at(f.op), r, x) : b.binary(s_k.at(f.op), x, r);
        }
    }
    return x;
}

} // namespace

/// LLVMFastMathFlags' contract bit (ir.h Op::fmf).
constexpr uint8_t CONTRACT = 32;

Value* apply(Builder& b,
             const HookDecl& hook,
             const Request& req,
             const std::map<std::string, Value*>& params,
             Value* v,
             const std::map<std::string, Value*>& coords,
             Value* valid,
             std::string& err)
{
    const auto it = req.hooks.find(hook.name);
    if(it == req.hooks.end() || it->second.empty())
    {
        return v; // unfused: no code at all
    }
    for(const std::string& c : hook.coords)
    {
        if(!coords.contains(c))
        {
            err = "hook '" + hook.name + "' is missing coordinate '" + c + "'";
            return v;
        }
    }
    if(!v->type.isFloatElem())
    {
        err = "hook '" + hook.name + "' applied to a non-float value " + v->type.str();
        return v;
    }
    if((valid != nullptr)
       && (valid->type.scalar != Scalar::I1 || valid->type.isPointer()
           || (valid->type.isVector() && valid->type.lanes != v->type.lanes)))
    {
        err = "hook '" + hook.name + "': valid must be an i1 or one i1 per lane of the value, got "
              + valid->type.str();
        return v;
    }
    // Vector values: lane l sits at vector_axis + l. The chain runs as vector ops.
    if(v->type.isVector() && (hook.vectorAxis.empty() || (!coords.contains(hook.vectorAxis))))
    {
        err = "hook '" + hook.name + "' got a vector value but declares no vector_axis";
        return v;
    }
    const Type ct = v->type.isVector() ? Type::vectorTy(hook.compute, v->type.lanes)
                                       : Type::scalarTy(hook.compute);
    // The chain's float operations may contract (LLVM "contract": a multiply feeding an add becomes one
    // fused multiply-add, one rounding), as the HIP kernels these hooks replace are compiled
    // (-ffp-contract=fast-honor-pragmas): scale * x + bias, gelu's polynomial, and the like. Only the chain's
    // own operations carry it; the kernel's value v and everything outside keep the kernel's flags.
    const uint8_t kernelFlags = b.fastMath();
    b.setFastMath(static_cast<uint8_t>(kernelFlags | CONTRACT));
    Value* y
        = chain(b, hook, it->second, params, v->type == ct ? v : b.cast(v, ct), coords, valid, err);
    b.setFastMath(kernelFlags);
    y = y->type == v->type ? y : b.cast(y, v->type);
    // F2: invalid positions keep v (one select for a whole-vector predicate, a lane select otherwise).
    return (valid != nullptr) ? b.select(valid, y, v) : y;
}

} // namespace jitkc::fusion
