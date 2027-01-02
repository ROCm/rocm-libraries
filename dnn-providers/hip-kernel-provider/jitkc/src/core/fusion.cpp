// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "core/fusion.h"
#include "core/input_limits.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <numbers>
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
    if(const auto err = jsonNestingError(descriptorJson, "the document"); !err.empty())
    {
        return "descriptor: " + err;
    }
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
    if(const auto err = jsonNestingError(text, "the request"); !err.empty())
    {
        return "fusion request: " + err;
    }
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

// The activations' numerics (the HIP conv epilogue's forms, matched to PyTorch's results).
//
// Built from the hardware exp2, log2 and reciprocal (LLVM "afn": v_exp_f32, v_log_f32, v_rcp_f32, 1 ulp
// each) with correction terms, rather than llvm.exp and IEEE division, which cost several times the
// instructions. "afn" alone: NaN stays NaN and the infinities keep their limits. Every form avoids the
// cancellations of the textbook formulas (1 + tanh and 1 + erf in the negative tails, e^v - 1 and
// 2 sigmoid(2v) - 1 near 0, log(1 + e) for small e), so each stays within a few f32 ulp of the exact
// function (gelu_tanh: of the formula; its gate's rounding of u carries |4u| 2^-24 into the tail).
// Gated forms multiply (x * gate), so at -inf they give NaN like PyTorch's silu and gelu.
class Activations
{
public:
    Activations(Builder& b, const std::function<Value*(double)>& c, Scalar compute)
        : _b(b)
        , _c(c)
        // exp2 overflows past 2^15 in half: the correction stays below its range there.
        , _expLimit(compute == Scalar::F16 ? 15.0 : 128.0)
        , _compute(compute)
    {
    }

    /// e^v, within 2 ulp; 0 at -inf, inf at +inf, NaN for NaN.
    Value* exp(Value* v)
    {
        return expParts(v, nullptr);
    }

    /// 1 / (1 + e^-v): 0 at -inf, 1 at +inf.
    Value* sigmoid(Value* v)
    {
        return rcp(add(c(1.0), exp(neg(v))));
    }

    /// tanh: below |v| 0.625 the odd minimax polynomial v + v^3 P(v^2), above it
    /// 1 - 2 / (e^(2|v|) + 1) signed like v; +-1 at +-inf.
    Value* tanh(Value* v)
    {
        Value* a = abs(v);
        Value* s = mul(a, a);
        Value* p = horner(s,
                          {-0.005704977549612522,
                           0.020639078691601753,
                           -0.05373971164226532,
                           0.13331441581249237,
                           -0.3333328068256378});
        Value* small = mul(v, _b.fma(s, p, c(1.0))); // v (1 + s P): tanh(-0) = -0
        // 2 / (e^(2|v|) + 1) is under 0.45 here and falls faster than exp2's argument rounding grows.
        Value* large = sub(c(1.0), mul(c(2.0), rcp(add(c(1.0), fastExp(mul(c(2.0), a))))));
        return select(lt(a, c(0.625)), small, select(lt(v, c(0.0)), neg(large), large));
    }

    /// erf: below |v| 0.5 the odd polynomial v P(v^2) (relative); above it Abramowitz & Stegun 7.1.26,
    /// 1 - t P(t) e^(-v^2) with t = 1 / (1 + 0.3275911 |v|), absolute error 1.5e-7 against results of
    /// 0.52 and up, signed like v.
    Value* erf(Value* v)
    {
        Value* a = abs(v);
        Value* p = horner(mul(v, v),
                          {0.004742801189422607,
                           -0.026768401265144348,
                           0.11282978951931,
                           -0.37612614035606384,
                           1.1283791065216064});
        Value* small = mul(v, p);
        Value* t = rcp(_b.fma(c(0.3275911), a, c(1.0)));
        Value* q = mul(
            horner(t, {1.061405429, -1.453152027, 1.421413741, -0.284496736, 0.254829592}), t);
        Value* large = sub(c(1.0), mul(q, fastExp(neg(mul(a, a)))));
        return select(lt(a, c(0.5)), small, select(lt(v, c(0.0)), neg(large), large));
    }

    /// GELU with the normal CDF, x 0.5 erfc(-x / sqrt 2): the gate is 0.5 erfc(|x| / sqrt 2) at or
    /// below 0 and 1 minus it above, with |x| / sqrt 2 and its square kept to twice the precision.
    Value* geluErf(Value* v)
    {
        constexpr double RSQRT2 = 0.707106769084930419921875; // 1 / sqrt 2 rounded to float
        constexpr double RSQRT2_LO = 1.2101617485882343e-8; // 1 / sqrt 2 minus that
        Value* a = abs(v);
        Value* zh = mul(a, c(RSQRT2));
        Value* zl = add(_b.fma(a, c(RSQRT2), neg(zh)), mul(a, c(RSQRT2_LO)));
        Value* half = mul(c(0.5), erfc(zh, zl));
        return mul(v, select(le(v, c(0.0)), half, sub(c(1.0), half)));
    }

    /// GELU with the tanh approximation, as x sigmoid(2u), u = sqrt(2 / pi) (x + 0.044715 x^3).
    Value* geluTanh(Value* v)
    {
        Value* inner = mul(c(0.79788456080286536), _b.fma(mul(c(0.044715), v), mul(v, v), v));
        return mul(v, sigmoid(mul(c(2.0), inner)));
    }

    /// ELU: v above 0; at or below, alpha (e^v - 1), as the polynomial v + v^2 P(v) above -0.5. Below
    /// it e^v is under 0.61, so exp2's argument rounding stays far below an ulp of e^v - 1.
    Value* elu(Value* v, Value* alpha)
    {
        Value* p = horner(v,
                          {0.0011259219609200954,
                           0.008193294517695904,
                           0.04163204878568649,
                           0.16666288673877716,
                           0.49999985098838806});
        Value* small = mul(v, _b.fma(v, p, c(1.0))); // v (1 + v P): elu(-0) = -0
        Value* below = mul(alpha, select(gt(v, c(-0.5)), small, sub(fastExp(v), c(1.0))));
        return select(gt(v, c(0.0)), v, below);
    }

    /// Softplus as PyTorch computes it: v where beta v > 20, else log(1 + e^(beta v)) / beta, as
    /// (max(beta v, 0) + log(1 + e^-|beta v|)) / beta so the exponential never overflows.
    Value* softplus(Value* v, Value* beta, bool unitBeta)
    {
        Value* bv = unitBeta ? v : mul(beta, v);
        Value* smooth = add(_b.binary(OpKind::MAX, bv, c(0.0)), log1pUnit(exp(neg(abs(bv)))));
        if(!unitBeta)
        {
            smooth = _b.binary(OpKind::DIV, smooth, beta);
        }
        return select(gt(bv, c(20.0)), v, smooth);
    }

private:
    static constexpr uint8_t AFN = 64;
    static constexpr uint8_t ARCP = 16;
    static constexpr double LOG2E = std::numbers::log2e; // rounded to float by the constant
    static constexpr double LOG2E_LO = 1.925963033500011e-8; // log2(e) minus its float
    static constexpr double LN2 = std::numbers::ln2;

    Value* c(double d) const
    {
        return _c(d);
    }
    Value* add(Value* x, Value* y)
    {
        return _b.binary(OpKind::ADD, x, y);
    }
    Value* sub(Value* x, Value* y)
    {
        return _b.binary(OpKind::SUB, x, y);
    }
    Value* mul(Value* x, Value* y)
    {
        return _b.binary(OpKind::MUL, x, y);
    }
    Value* neg(Value* x)
    {
        return _b.unary(OpKind::NEG, x);
    }
    Value* abs(Value* x)
    {
        return _b.unary(OpKind::ABS, x);
    }
    Value* lt(Value* x, Value* y)
    {
        return _b.cmp(CmpPred::LT, x, y);
    }
    Value* le(Value* x, Value* y)
    {
        return _b.cmp(CmpPred::LE, x, y);
    }
    Value* gt(Value* x, Value* y)
    {
        return _b.cmp(CmpPred::GT, x, y);
    }
    Value* select(Value* k, Value* x, Value* y)
    {
        return _b.select(k, x, y);
    }

    /// One op with extra fast-math flags.
    template <typename F>
    Value* with(uint8_t flags, F&& build)
    {
        const uint8_t saved = _b.fastMath();
        _b.setFastMath(static_cast<uint8_t>(saved | flags));
        Value* r = build();
        _b.setFastMath(saved);
        return r;
    }
    /// Builds with contraction off: every multiply and add rounds on its own.
    template <typename F>
    void strict(F&& build)
    {
        const uint8_t saved = _b.fastMath();
        _b.setFastMath(static_cast<uint8_t>(saved & ~FMF_CONTRACT));
        build();
        _b.setFastMath(saved);
    }
    /// The hardware instruction per lane in float (llvm.amdgcn.<name>.f32: no denormal scaling, as
    /// the HIP epilogue's __builtin_amdgcn_*); otherwise the generic op with "afn".
    template <typename F>
    Value* hardware(const char* name, Value* v, F&& generic)
    {
        if(_compute != Scalar::F32)
        {
            return with(AFN | ARCP, generic);
        }
        const std::string intrinsic = std::string("llvm.amdgcn.") + name + ".f32";
        const Type f32 = Type::scalarTy(Scalar::F32);
        if(!v->type.isVector())
        {
            return _b.intrinsic(intrinsic, f32, {v});
        }
        std::vector<Value*> lanes;
        lanes.reserve(v->type.lanes);
        for(uint32_t l = 0; l < v->type.lanes; ++l)
        {
            lanes.push_back(_b.intrinsic(intrinsic, f32, {_b.vecExtract(v, l)}));
        }
        return _b.vecBuild(lanes);
    }
    Value* exp2(Value* v)
    {
        return hardware("exp2", v, [&] { return _b.unary(OpKind::EXP2, v); });
    }
    /// e^v as exp2(v log2 e) rounds: relative error about |v| 2^-24, for terms whose error is
    /// dwarfed by what they are added to.
    Value* fastExp(Value* v)
    {
        return exp2(mul(v, c(LOG2E)));
    }
    Value* log2(Value* v)
    {
        return hardware("log", v, [&] { return _b.unary(OpKind::LOG2, v); });
    }
    Value* rcp(Value* v)
    {
        return hardware("rcp", v, [&] { return _b.binary(OpKind::DIV, c(1.0), v); });
    }

    /// Horner's rule, coefficients from the highest power down.
    Value* horner(Value* x, std::initializer_list<double> coefficients)
    {
        Value* p = nullptr;
        for(const double k : coefficients)
        {
            p = p != nullptr ? _b.fma(p, x, c(k)) : c(k);
        }
        return p;
    }

    /// e^(hi + lo) for |lo| far below 1 (lo null: 0): exp2(hi log2 e), corrected to first order by the
    /// rounding of that product and by lo. Past the exponent range the result is inf, 0 or a flushed
    /// subnormal, and the correction (possibly NaN: inf - inf) is dropped.
    Value* expParts(Value* hi, Value* lo)
    {
        Value* y = mul(hi, c(LOG2E));
        Value* r = _b.fma(hi, c(LOG2E_LO), _b.fma(hi, c(LOG2E), neg(y)));
        if(lo != nullptr)
        {
            r = _b.fma(lo, c(LOG2E), r);
        }
        Value* e = exp2(y);
        return select(lt(abs(y), c(_expLimit)), _b.fma(e, mul(r, c(LN2)), e), e);
    }

    /// erfc(z) for z >= 0 given as zh + zl (zl null: 0), from the Chebyshev fit of Numerical Recipes'
    /// erfcc: t e^(-z^2 + P(t)), t = 1 / (1 + z / 2), fractional error 1.2e-7; z^2 kept to twice the
    /// precision so the tail's exponent loses nothing to its rounding. 0 at +inf, NaN for NaN.
    Value* erfc(Value* zh, Value* zl)
    {
        Value* t = rcp(_b.fma(c(0.5), zh, c(1.0)));
        Value* p = horner(t,
                          {0.17087277,
                           -0.82215223,
                           1.48851587,
                           -1.13520398,
                           0.27886807,
                           -0.18628806,
                           0.09678418,
                           0.37409196,
                           1.00002368,
                           -1.26551223});
        // Error-free transforms: h must be the rounded square that l and the sums correct, so no
        // multiply here may fuse into an add (nocontract).
        Value* s = nullptr;
        Value* lo = nullptr;
        strict([&] {
            Value* h = mul(zh, zh);
            Value* l = _b.fma(zh, zh, neg(h));
            if(zl != nullptr)
            {
                l = _b.fma(mul(c(2.0), zh), zl, l);
            }
            // -z^2 + P(t) as s + its rounding (Fast2Sum, exact where z^2 >= |P|; where it is not,
            // both are small and so is the rounding), then one corrected exponential.
            s = sub(p, h);
            lo = sub(sub(p, add(s, h)), l);
        });
        return mul(t, expParts(s, lo));
    }

    /// log(1 + e) for e in [0, 1], relative for small e: log(u) e / (u - 1) with u = 1 + e corrects
    /// the rounding of u (Goldberg), and e itself where u rounds to 1.
    Value* log1pUnit(Value* e)
    {
        Value* u = add(c(1.0), e);
        Value* l = mul(log2(u), c(LN2));
        return select(_b.cmp(CmpPred::EQ, u, c(1.0)), e, mul(l, mul(e, rcp(sub(u, c(1.0))))));
    }

    Builder& _b;
    const std::function<Value*(double)>& _c;
    double _expLimit;
    Scalar _compute;
};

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
    Activations act(b, c, hook.compute);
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
            // hipDNN/cuDNN relu: v <= lo -> slope * (v - lo) + lo; v >= hi -> hi; else v. The
            // compares are ordered, so NaN falls through to v and propagates, as in PyTorch and the
            // unfused pointwise kernels (minnum/maxnum would turn it into lo or hi).
            Value* upper = x;
            if(f.attrs.contains("hi"))
            {
                Value* hi = attr(f, "hi", 0.0);
                upper = b.select(b.cmp(CmpPred::GE, x, hi), hi, x);
            }
            Value* lo = attr(f, "lo", 0.0);
            Value* below = isConst(f, "slope", 0.0)
                               ? lo
                               : b.fma(attr(f, "slope", 0.0), b.binary(OpKind::SUB, x, lo), lo);
            x = b.select(b.cmp(CmpPred::LE, x, lo), below, upper);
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
            x = act.erf(x);
        }
        else if(f.op == "sigmoid")
        {
            x = act.sigmoid(x);
        }
        else if(f.op == "silu")
        {
            x = b.binary(OpKind::MUL, x, act.sigmoid(x));
        }
        else if(f.op == "swish")
        {
            Value* beta = attr(f, "beta", 1.0);
            x = b.binary(OpKind::MUL,
                         x,
                         act.sigmoid(isConst(f, "beta", 1.0) ? x : b.binary(OpKind::MUL, beta, x)));
        }
        else if(f.op == "tanh")
        {
            x = act.tanh(x);
        }
        else if(f.op == "gelu" || f.op == "gelu_tanh")
        {
            x = act.geluTanh(x);
        }
        else if(f.op == "gelu_erf")
        {
            x = act.geluErf(x);
        }
        else if(f.op == "elu")
        {
            x = act.elu(x, attr(f, "alpha", 1.0));
        }
        else if(f.op == "softplus")
        {
            x = act.softplus(x, attr(f, "beta", 1.0), isConst(f, "beta", 1.0));
        }
        else if(f.op == "clamp")
        {
            // PyTorch's clamp: min(max(v, lo), hi) with NaN propagating (ordered compares let NaN
            // through; minnum/maxnum would not).
            Value* lo = attr(f, "lo", 0.0);
            Value* hi = attr(f, "hi", 0.0);
            Value* t = b.select(b.cmp(CmpPred::LT, x, lo), lo, x);
            x = b.select(b.cmp(CmpPred::GT, t, hi), hi, t);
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
    // The chain's float operations contract (LLVM "contract": a multiply feeding an add becomes one
    // fused multiply-add, one rounding), as the HIP kernels these hooks replace are compiled
    // (-ffp-contract=fast-honor-pragmas): scale * x + bias, gelu's polynomial, and the like. That is
    // jitkc's default too (DEFAULT_FMF); the chain contracts even where the kernel calls the hook inside
    // a nocontract scope. The kernel's value v and everything outside keep the kernel's flags.
    const uint8_t kernelFlags = b.fastMath();
    b.setFastMath(static_cast<uint8_t>(kernelFlags | FMF_CONTRACT));
    Value* y
        = chain(b, hook, it->second, params, v->type == ct ? v : b.cast(v, ct), coords, valid, err);
    b.setFastMath(kernelFlags);
    y = y->type == v->type ? y : b.cast(y, v->type);
    // F2: invalid positions keep v (one select for a whole-vector predicate, a lane select otherwise).
    return (valid != nullptr) ? b.select(valid, y, v) : y;
}

} // namespace jitkc::fusion
