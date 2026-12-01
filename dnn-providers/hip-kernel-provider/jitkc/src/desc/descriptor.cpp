// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "desc/descriptor.h"

#include "core/portable_math.h"

#include <nlohmann/json.hpp>

#include <bit>
#include <cctype>
#include <set>
#include <sstream>

namespace jitkc::desc
{

using json = nlohmann::json;

const Knob* Descriptor::knob(const std::string& name) const
{
    for(const Knob& k : knobs)
        if(k.name == name)
            return &k;
    return nullptr;
}

const LetDecl* Descriptor::let(const std::string& name) const
{
    for(const LetDecl& l : lets)
        if(l.name == name)
            return &l;
    return nullptr;
}

std::vector<std::string> Descriptor::baseNames(const Expr& e) const
{
    std::vector<std::string> out, todo = e.names();
    std::set<std::string> seen;
    while(!todo.empty())
    {
        std::string n = todo.back();
        todo.pop_back();
        if(!seen.insert(n).second)
            continue;
        if(const LetDecl* l = let(n))
        {
            for(const std::string& m : l->expr.names())
                todo.push_back(m);
            continue;
        }
        out.push_back(n);
    }
    return out;
}

namespace
{

// Evaluates lets on demand over a base environment. Lets are acyclic in a parsed descriptor; the
// depth bound keeps a corrupt metadata file from recursing without end.
template <class Lookup>
Expr::Env letEnv(Expr::Env base, Lookup lookup)
{
    auto depth = std::make_shared<int>(0);
    auto self = std::make_shared<Expr::Env>();
    std::weak_ptr<Expr::Env> weak = self; // the returned wrapper owns `self`: no reference cycle
    *self = [base, lookup, depth, weak](const std::string& n) -> std::optional<Val> {
        if(auto v = base(n))
            return v;
        const Expr* e = lookup(n);
        auto env = weak.lock();
        if(!e || !env || *depth > 64)
            return std::nullopt;
        ++*depth;
        std::string err;
        auto v = e->eval(*env, err);
        --*depth;
        return v;
    };
    return [self](const std::string& n) { return (*self)(n); };
}

} // namespace

Expr::Env Descriptor::withLets(Expr::Env base) const
{
    if(lets.empty())
        return base;
    auto ls = std::make_shared<std::vector<LetDecl>>(lets);
    return letEnv(std::move(base), [ls](const std::string& n) -> const Expr* {
        for(const LetDecl& l : *ls)
            if(l.name == n)
                return &l.expr;
        return nullptr;
    });
}

Expr::Env withLetTexts(Expr::Env base,
                       std::shared_ptr<const std::vector<std::pair<std::string, std::string>>> lets)
{
    if(!lets || lets->empty())
        return base;
    auto parsed = std::make_shared<std::vector<std::pair<std::string, Expr>>>();
    for(const auto& [n, text] : *lets)
    {
        std::string err;
        if(auto e = Expr::parse(text, err))
            parsed->emplace_back(n, *e);
    }
    return letEnv(std::move(base), [parsed](const std::string& n) -> const Expr* {
        for(const auto& [name, e] : *parsed)
            if(name == n)
                return &e;
        return nullptr;
    });
}

bool Descriptor::isRuntimeName(const std::string& n) const
{
    for(const ParamDecl& p : params)
    {
        if(p.name == n)
            return true;
        for(const ParamFieldDecl& f : p.fields)
            if(f.name == n)
                return true;
    }
    return false;
}

std::string Knob::checkValue(const Val& v) const
{
    switch(kind)
    {
    case Kind::Bool:
        if(!std::holds_alternative<bool>(v))
            return "knob '" + name + "' expects a bool, got " + valStr(v);
        return {};
    case Kind::Enum:
        if(!std::holds_alternative<std::string>(v))
            return "knob '" + name + "' expects one of its enum strings, got " + valStr(v);
        break;
    case Kind::Int:
        if(!std::holds_alternative<int64_t>(v))
            return "knob '" + name + "' expects an integer, got " + valStr(v);
        break;
    }
    if(!values.empty())
    {
        for(const Val& x : values)
            if(x == v)
                return {};
        std::string dom;
        for(const Val& x : values)
            dom += (dom.empty() ? "" : ", ") + valStr(x);
        return "knob '" + name + "' = " + valStr(v) + " is not in its domain {" + dom + "}";
    }
    if(kind == Kind::Int)
    {
        int64_t i = std::get<int64_t>(v);
        if(lo && i < *lo)
            return "knob '" + name + "' = " + std::to_string(i) + " is below its minimum "
                   + std::to_string(*lo);
        if(hi && i > *hi)
            return "knob '" + name + "' = " + std::to_string(i) + " is above its maximum "
                   + std::to_string(*hi);
        if(step > 1 && !jitkc::congruent(i, lo.value_or(0), step))
            return "knob '" + name + "' = " + std::to_string(i) + " is not on its step "
                   + std::to_string(step);
        if(pow2 && (i <= 0 || (i & (i - 1)) != 0))
            return "knob '" + name + "' = " + std::to_string(i) + " must be a power of two";
    }
    return {};
}

std::vector<Val> Knob::enumerate(size_t maxCount) const
{
    if(!values.empty())
        return values;
    if(kind == Kind::Bool)
        return {Val(false), Val(true)};
    std::vector<Val> out;
    if(kind != Kind::Int || !lo || !hi)
        return out;
    // Bounded walk: a range like [1, 2^62] with pow2 holds few values but spans 2^62 steps, so
    // pow2 ranges walk the powers of two, and every walk stops after a fixed number of probes.
    const int64_t st = std::max<int64_t>(step, 1);
    size_t probes = 0;
    for(int64_t i = *lo; i <= *hi && out.size() < maxCount && probes < (size_t(1) << 20); ++probes)
    {
        if(checkValue(Val(i)).empty())
            out.push_back(Val(i));
        int64_t next;
        if(pow2 && st == 1 && i > 0)
            next = int64_t(1) << std::min(
                       62, 64 - std::countl_zero(static_cast<uint64_t>(i))); // next power of two
        else if(jitkc::addOverflow(i, st, &next))
            break;
        if(next <= i)
            break;
        i = next;
    }
    return out;
}

static std::optional<Val> jsonToVal(const json& j)
{
    if(j.is_boolean())
        return Val(j.get<bool>());
    if(j.is_number_integer())
        return Val(j.get<int64_t>());
    if(j.is_string())
        return Val(j.get<std::string>());
    return std::nullopt;
}

static std::string parseExpr(const json& j, const std::string& where, Expr& out)
{
    std::string text;
    if(j.is_string())
        text = j.get<std::string>();
    else if(j.is_number_integer())
        text = std::to_string(j.get<int64_t>());
    else if(j.is_boolean())
        text = j.get<bool>() ? "true" : "false";
    else
        return where + ": expected an expression string";
    std::string err;
    auto e = Expr::parse(text, err);
    if(!e)
        return where + ": " + err + " in '" + text + "'";
    out = *e;
    return {};
}

// Rejects keys a descriptor section does not define (a misspelt "aplicability" is silently
// ignored otherwise). Returns the diagnostic, or "".
static std::string
    checkKeys(const json& obj, std::initializer_list<const char*> allowed, const std::string& where)
{
    if(!obj.is_object())
        return {};
    for(const auto& item : obj.items())
    {
        bool known = false;
        for(const char* a : allowed)
            known |= item.key() == a;
        if(known)
            continue;
        std::string list;
        for(const char* a : allowed)
            list += (list.empty() ? "" : ", ") + std::string(a);
        return "descriptor: unknown key '" + item.key() + "' in " + where + " (known: " + list
               + ")";
    }
    return {};
}

static bool isIdentifier(const std::string& s)
{
    if(s.empty() || !(std::isalpha(static_cast<unsigned char>(s[0])) || s[0] == '_'))
        return false;
    for(char c : s)
        if(!(std::isalnum(static_cast<unsigned char>(c)) || c == '_'))
            return false;
    return true;
}

static bool isTargetFactName(const std::string& n)
{
    return n.rfind("target.", 0) == 0 && targetFact("gfx1151", n.substr(7)).has_value();
}

static std::string parseDescriptorJson(const std::string& text, Descriptor& d);

std::string parseDescriptor(const std::string& text, Descriptor& d)
{
    // Wrong JSON types anywhere ("name": 5, "noalias": "yes") surface as nlohmann type errors;
    // they are descriptor errors, not internal ones.
    try
    {
        return parseDescriptorJson(text, d);
    }
    catch(const std::exception& e)
    {
        return std::string("descriptor: wrong value type: ") + e.what();
    }
}

// A name an expression in a tensor or let may read: a param or field, a knob, a let, a target fact.
static std::string
    unknownNameIn(const Descriptor& d, const Expr& e, const std::set<std::string>& letNames)
{
    for(const std::string& n : e.names())
        if(!d.isRuntimeName(n) && !d.knob(n) && !letNames.count(n) && !isTargetFactName(n))
            return n;
    return {};
}

// "let": {"name": "expression", ...}. Names are new identifiers; expressions read params, knobs,
// target facts and other lets, without a cycle. Stored so that each let follows those it reads.
static std::string parseLets(const json& j, Descriptor& d)
{
    if(!j.contains("let"))
        return {};
    const json& lj = j["let"];
    if(!lj.is_object())
        return "descriptor: let must be an object of name: expression";
    std::vector<LetDecl> pending;
    std::set<std::string> names;
    for(const auto& item : lj.items())
    {
        const std::string& n = item.key();
        if(!isIdentifier(n))
            return "descriptor: let name '" + n + "' is not an identifier";
        if(d.isRuntimeName(n) || d.knob(n))
            return "descriptor: let '" + n + "' is also a param or knob";
        LetDecl l{n, {}};
        if(auto e = parseExpr(item.value(), "let '" + n + "'", l.expr); !e.empty())
            return "descriptor: " + e;
        pending.push_back(l);
        names.insert(n);
    }
    for(const LetDecl& l : pending)
        if(auto u = unknownNameIn(d, l.expr, names); !u.empty())
            return "descriptor: let '" + l.name + "' reads unknown name '" + u
                   + "' (a let reads params, knobs, target facts and other lets)";
    // Order by dependency; whatever cannot be placed is on a cycle.
    std::set<std::string> placed;
    while(!pending.empty())
    {
        size_t before = pending.size();
        for(auto it = pending.begin(); it != pending.end();)
        {
            bool ready = true;
            for(const std::string& n : it->expr.names())
                ready &= !names.count(n) || placed.count(n);
            if(!ready)
            {
                ++it;
                continue;
            }
            placed.insert(it->name);
            d.lets.push_back(*it);
            it = pending.erase(it);
        }
        if(pending.size() == before)
            return "descriptor: let '" + pending.front().name + "' depends on itself";
    }
    return {};
}

// "tensor": {"dims": [...], "strides": [...]} on a pointer param.
static std::string parseTensor(const json& tj, const Descriptor& d, ParamDecl& p)
{
    const std::string where = "param '" + p.name + "' tensor";
    if(!tj.is_object())
        return "descriptor: " + where + " must be an object with dims (and strides)";
    if(auto e = checkKeys(tj, {"dims", "strides", "doc"}, where); !e.empty())
        return e;
    std::set<std::string> letNames;
    for(const LetDecl& l : d.lets)
        letNames.insert(l.name);
    TensorDecl t;
    for(const char* key : {"dims", "strides"})
    {
        if(!tj.contains(key))
            continue;
        const json& arr = tj[key];
        if(!arr.is_array() || arr.empty())
            return "descriptor: " + where + "." + key + " must be a non-empty list of expressions";
        auto& out = std::string(key) == "dims" ? t.dims : t.strides;
        for(const json& x : arr)
        {
            Expr e;
            if(auto err = parseExpr(x, where + "." + key, e); !err.empty())
                return "descriptor: " + err;
            if(auto u = unknownNameIn(d, e, letNames); !u.empty())
                return "descriptor: " + where + "." + key + " '" + e.text()
                       + "' reads unknown name '" + u + "'";
            out.push_back(e);
        }
    }
    if(t.dims.empty())
        return "descriptor: " + where + " needs dims";
    if(!t.strides.empty() && t.strides.size() != t.dims.size())
        return "descriptor: " + where + " has " + std::to_string(t.dims.size()) + " dims but "
               + std::to_string(t.strides.size()) + " strides";
    p.tensor = t;
    return {};
}

// "op": {"name": "...", "bind": {kernel name: role expression}, "require": [...], "doc": "..."}.
static std::string parseOp(const json& j, Descriptor& d)
{
    if(!j.contains("op"))
        return {};
    const json& oj = j["op"];
    if(!oj.is_object())
        return "descriptor: op must be an object with a name";
    if(auto e = checkKeys(oj, {"name", "bind", "require", "doc"}, "op"); !e.empty())
        return e;
    OpBinding op;
    op.name = oj.value("name", "");
    op.doc = oj.value("doc", "");
    if(!isIdentifier(op.name))
        return "descriptor: op needs a name (an identifier naming the operation)";
    if(oj.contains("bind"))
    {
        if(!oj["bind"].is_object())
            return "descriptor: op.bind must be an object of kernel name: role expression";
        for(const auto& item : oj["bind"].items())
        {
            const std::string& n = item.key();
            const ParamDecl* param = nullptr;
            for(const ParamDecl& p : d.params)
                if(p.name == n)
                    param = &p;
            if(param && param->isStruct())
                return "descriptor: op.bind names struct param '" + n + "'; bind its fields";
            if(!d.isRuntimeName(n) && !d.knob(n))
                return "descriptor: op.bind names '" + n
                       + "', which is not a param, struct field or knob of the kernel";
            Expr e;
            if(auto err = parseExpr(item.value(), "op.bind '" + n + "'", e); !err.empty())
                return "descriptor: " + err;
            op.bind.emplace_back(n, e);
        }
    }
    for(const json& r : oj.value("require", json::array()))
    {
        Expr e;
        if(auto err = parseExpr(r, "op.require", e); !err.empty())
            return "descriptor: " + err;
        op.require.push_back(e);
    }
    d.op = op;
    return {};
}

static std::string parseDescriptorJson(const std::string& text, Descriptor& d)
{
    json j;
    try
    {
        j = json::parse(text);
    }
    catch(const std::exception& e)
    {
        return std::string("descriptor: invalid JSON: ") + e.what();
    }
    d.sourceText = text;
    if(!j.is_object())
        return "descriptor: the document must be a JSON object";
    d.schema = j.value("schema", "");
    if(d.schema != "jitkc.descriptor/v0")
        return "descriptor: schema must be \"jitkc.descriptor/v0\" (got \"" + d.schema + "\")";
    if(auto e = checkKeys(j,
                          {"schema",
                           "name",
                           "kernel",
                           "entry",
                           "doc",
                           "params",
                           "knobs",
                           "constraints",
                           "applicability",
                           "launch",
                           "fusion",
                           "std",
                           "module_paths",
                           "hipdnn",
                           "catalog",
                           "let",
                           "op"},
                          "the descriptor");
       !e.empty())
        return e;
    d.name = j.value("name", "");
    if(d.name.empty())
        return "descriptor: missing name";
    d.kernelFile = j.value("kernel", d.name + ".jitkc");
    d.entry = j.value("entry", d.name);

    std::vector<std::pair<size_t, json>> tensorJson; // param index, its "tensor" section
    for(const json& p : j.value("params", json::array()))
    {
        ParamDecl pd;
        pd.name = p.value("name", "");
        pd.typeTemplate = p.value("type", "");
        if(auto e = checkKeys(p,
                              {"name",
                               "type",
                               "doc",
                               "noalias",
                               "readonly",
                               "writeonly",
                               "align",
                               "facts",
                               "fields",
                               "host_only",
                               "tensor"},
                              "param '" + pd.name + "'");
           !e.empty())
            return e;
        if(p.contains("fields"))
        {
            if(pd.typeTemplate.empty())
                pd.typeTemplate = "struct";
            if(pd.typeTemplate != "struct" || !p["fields"].is_array() || p["fields"].empty())
                return "descriptor: param '" + pd.name
                       + "' with fields must have type \"struct\" and a non-empty field list";
            for(const json& f : p["fields"])
            {
                if(auto e = checkKeys(f, {"name", "type", "doc"}, "a field of '" + pd.name + "'");
                   !e.empty())
                    return e;
                ParamFieldDecl fd;
                fd.name = f.value("name", "");
                fd.typeTemplate = f.value("type", "");
                fd.doc = f.value("doc", "");
                if(fd.name.empty() || fd.typeTemplate.empty())
                    return "descriptor: every field of struct param '" + pd.name
                           + "' needs a name and a type";
                pd.fields.push_back(fd);
            }
        }
        else if(pd.typeTemplate == "struct")
            return "descriptor: struct param '" + pd.name + "' needs fields";
        if(pd.name.empty() || pd.typeTemplate.empty())
            return "descriptor: every param needs a name and a type";
        pd.attrs.noalias = p.value("noalias", false);
        pd.attrs.readonly = p.value("readonly", false);
        pd.attrs.writeonly = p.value("writeonly", false);
        int64_t align = p.value("align", int64_t(0));
        if(align < 0 || align > (int64_t(1) << 16) || (align & (align - 1)) != 0)
            return "descriptor: param '" + pd.name + "' align must be a power of two <= 65536";
        pd.attrs.align = static_cast<uint32_t>(align);
        pd.doc = p.value("doc", "");
        pd.hostOnly = p.value("host_only", false);
        if(pd.hostOnly
           && (pd.isStruct() || !ir::parseType(pd.typeTemplate)
               || !ir::parseType(pd.typeTemplate)->isScalar()))
            return "descriptor: host_only param '" + pd.name + "' must be a scalar";
        for(const json& f : p.value("facts", json::array()))
        {
            Expr e;
            if(auto err = parseExpr(f, "param '" + pd.name + "' fact", e); !err.empty())
                return "descriptor: " + err;
            pd.facts.push_back(e);
        }
        std::vector<std::string> newNames{pd.name};
        for(const ParamFieldDecl& f : pd.fields)
            newNames.push_back(f.name);
        for(size_t i = 0; i < newNames.size(); ++i)
        {
            for(size_t k = 0; k < i; ++k)
                if(newNames[k] == newNames[i])
                    return "descriptor: duplicate param or field '" + newNames[i] + "'";
            for(const ParamDecl& prev : d.params)
            {
                if(prev.name == newNames[i])
                    return "descriptor: duplicate param '" + newNames[i] + "'";
                for(const ParamFieldDecl& f : prev.fields)
                    if(f.name == newNames[i])
                        return "descriptor: duplicate param or field '" + newNames[i] + "'";
            }
        }
        if(p.contains("tensor"))
        {
            if(pd.isStruct() || pd.hostOnly || pd.typeTemplate.rfind("ptr<", 0) != 0)
                return "descriptor: param '" + pd.name
                       + "' has a tensor section but is not a pointer; only pointer params "
                         "address tensors";
            tensorJson.emplace_back(d.params.size(), p["tensor"]);
        }
        d.params.push_back(pd);
    }

    for(const json& kj : j.value("knobs", json::array()))
    {
        Knob k;
        k.name = kj.value("name", "");
        if(k.name.empty())
            return "descriptor: every knob needs a name";
        if(auto e = checkKeys(
               kj,
               {"name", "type", "role", "doc", "values", "range", "step", "pow2", "default"},
               "knob '" + k.name + "'");
           !e.empty())
            return e;
        std::string type = kj.value("type", "int");
        k.kind = type == "enum"   ? Knob::Kind::Enum
                 : type == "bool" ? Knob::Kind::Bool
                                  : Knob::Kind::Int;
        if(type != "int" && type != "enum" && type != "bool")
            return "descriptor: knob '" + k.name + "' type must be int, enum or bool";
        std::string role = kj.value("role", "tuning");
        k.role = role == "semantic" ? Knob::Role::Semantic
                 : role == "bucket" ? Knob::Role::Bucket
                                    : Knob::Role::Tuning;
        k.doc = kj.value("doc", "");
        for(const json& v : kj.value("values", json::array()))
        {
            auto x = jsonToVal(v);
            if(!x)
                return "descriptor: knob '" + k.name
                       + "' has a value that is not int, bool or string";
            k.values.push_back(*x);
        }
        if(kj.contains("range"))
        {
            const json& r = kj["range"];
            if(!r.is_array() || r.size() != 2)
                return "descriptor: knob '" + k.name + "' range must be [lo, hi]";
            k.lo = r[0].get<int64_t>();
            k.hi = r[1].get<int64_t>();
            if(*k.lo > *k.hi)
                return "descriptor: knob '" + k.name + "' range [lo, hi] has lo > hi";
        }
        k.step = kj.value("step", int64_t(1));
        if(k.step < 1)
            return "descriptor: knob '" + k.name + "' step must be >= 1";
        k.pow2 = kj.value("pow2", false);
        if(kj.contains("default"))
            k.def = jsonToVal(kj["default"]);
        if(k.kind == Knob::Kind::Enum && k.values.empty())
            return "descriptor: enum knob '" + k.name + "' needs values";
        if(k.def)
            if(auto e = k.checkValue(*k.def); !e.empty())
                return "descriptor: default of " + e;
        if(d.isRuntimeName(k.name))
            return "descriptor: '" + k.name + "' is both a param and a knob";
        d.knobs.push_back(k);
    }

    auto exprList = [&](const char* key, std::vector<Expr>& out) -> std::string {
        for(const json& e : j.value(key, json::array()))
        {
            Expr x;
            if(auto err = parseExpr(e, key, x); !err.empty())
                return "descriptor: " + err;
            out.push_back(x);
        }
        return {};
    };
    if(auto e = exprList("constraints", d.constraints); !e.empty())
        return e;
    if(auto e = exprList("applicability", d.applicability); !e.empty())
        return e;

    if(j.contains("std"))
    {
        const json& sp = j["std"];
        std::string v = sp.is_string()            ? sp.get<std::string>()
                        : sp.is_number_unsigned() ? std::to_string(sp.get<uint64_t>())
                                                  : "";
        bool digits = !v.empty() && v.size() <= 4;
        for(char c : v)
            digits &= c >= '0' && c <= '9';
        if(!digits)
            return "descriptor: \"std\" must be the jitkc-std major version the kernel is written "
                   "against, e.g. \"std\": \"1\"";
        d.stdPin = std::to_string(std::stoul(v));
    }
    if(j.contains("module_paths"))
    {
        const json& mp = j["module_paths"];
        if(!mp.is_array())
            return "descriptor: module_paths must be an array of directory paths (relative to the "
                   "descriptor)";
        for(const json& p : mp)
        {
            if(!p.is_string() || p.get<std::string>().empty())
                return "descriptor: module_paths entries must be non-empty strings";
            d.modulePaths.push_back(p.get<std::string>());
        }
    }

    json launch = j.value("launch", json::object());
    if(auto e = checkKeys(launch, {"workgroup", "grid", "dynamic_lds"}, "launch"); !e.empty())
        return e;
    if(j.contains("fusion") && j["fusion"].is_object())
    {
        const json& fz = j["fusion"];
        if(auto e = checkKeys(fz, {"prologues", "epilogues"}, "fusion"); !e.empty())
            return e;
        for(const char* kind : {"prologues", "epilogues"})
            for(const json& h : fz.value(kind, json::array()))
                if(auto e = checkKeys(h,
                                      {"name", "param", "coords", "vector_axis", "compute", "doc"},
                                      std::string("fusion.") + kind);
                   !e.empty())
                    return e;
    }
    auto dims = [&](const char* key, Expr* out) -> std::string {
        json arr = launch.value(key, json::array({1, 1, 1}));
        if(!arr.is_array() || arr.empty() || arr.size() > 3)
            return std::string("descriptor: launch.") + key + " must be a list of 1-3 expressions";
        for(size_t i = 0; i < 3; ++i)
        {
            json item = i < arr.size() ? arr[i] : json(1);
            if(auto e = parseExpr(item, std::string("launch.") + key, out[i]); !e.empty())
                return "descriptor: " + e;
        }
        return {};
    };
    if(auto e = dims("workgroup", d.launch.workgroup); !e.empty())
        return e;
    if(auto e = dims("grid", d.launch.grid); !e.empty())
        return e;
    if(launch.contains("dynamic_lds"))
    {
        Expr x;
        if(auto e = parseExpr(launch["dynamic_lds"], "launch.dynamic_lds", x); !e.empty())
            return "descriptor: " + e;
        d.launch.dynamicLds = x;
    }
    if(auto e = parseLets(j, d); !e.empty())
        return e;
    for(auto& [index, tj] : tensorJson)
        if(auto e = parseTensor(tj, d, d.params[index]); !e.empty())
            return e;
    if(auto e = parseOp(j, d); !e.empty())
        return e;
    // Workgroup sizes are baked into the code object, so they may only depend on knobs and target
    // facts (a let they read included).
    for(const Expr& e : d.launch.workgroup)
        for(const std::string& n : d.baseNames(e))
            if(d.isRuntimeName(n))
                return "descriptor: launch.workgroup uses param '" + n
                       + "'; it may only use knobs and target facts";
    for(const Expr& e : d.constraints)
        for(const std::string& n : d.baseNames(e))
            if(d.isRuntimeName(n))
                return "descriptor: constraint '" + e.text() + "' uses param '" + n
                       + "'; constraints are knob/target-only, put problem checks in applicability";
    return {};
}

namespace
{

// One row per supported target. Wave size is the compiler default (RDNA and gfx1250 run wave32).
// LDS is the per-workgroup allocation limit. Sources: LLVM AMDGPUUsage processor table; the gfx1250
// row (wave32 WMMA, 320 KB LDS, classed with CDNA as datacenter) is derived from rocKE
// platform/python/rocke/core/arch/data/arch_specs.json.
// Generic targets carry the facts every member of the family shares. gfx is the ISA major
// generation (gfx9 / gfx10 / gfx11 / gfx12). wmma layout is the WMMA operand/result lane layout family:
// gfx11 (RDNA3/3.5: A/B lanes 16-31 replicate lanes 0-15, result row 2r + lane/16), gfx12 (RDNA4:
// lanes 16-31 hold the second K half, result row r + 8 * (lane/16)), gfx1250 (its own atoms), or
// "" without WMMA. The intrinsic operand types differ too, so a kernel for one layout does not lower
// on another.
// clang-format off
const TargetInfo kTargets[] = {
    // Buffer resource DWORD3: 0x00027000 on gfx9 (CDNA), 0x31014000 on gfx10.3+ (CK Tile; the
    // gfx9 value makes every gfx11 buffer access out of range).
    // name            wave  lds      wmma   mfma   rdna   cdna   gfx  rsrc word3  wmma layout  min LLVM
    {"gfx906",          64,  65536,   false, false, false, false, 9,  0x00027000, "",          20}, // GCN5 (Vega 20): no matrix cores
    {"gfx908",          64,  65536,   false, true,  false, true,  9,  0x00027000, "",          20}, // CDNA1 (MI100)
    {"gfx90a",          64,  65536,   false, true,  false, true,  9,  0x00027000, "",          20},
    {"gfx942",          64,  65536,   false, true,  false, true,  9,  0x00027000, "",          20},
    {"gfx950",          64,  163840,  false, true,  false, true,  9,  0x00027000, "",          20},
    {"gfx9-4-generic",  64,  65536,   false, true,  false, true,  9,  0x00027000, "",          20}, // gfx942 + gfx950 (LDS of gfx942)
    {"gfx1030",         32,  65536,   false, false, true,  false, 10, 0x31014000, "",          20}, // RDNA2: no WMMA
    {"gfx1031",         32,  65536,   false, false, true,  false, 10, 0x31014000, "",          20},
    {"gfx1032",         32,  65536,   false, false, true,  false, 10, 0x31014000, "",          20},
    {"gfx1033",         32,  65536,   false, false, true,  false, 10, 0x31014000, "",          20},
    {"gfx1034",         32,  65536,   false, false, true,  false, 10, 0x31014000, "",          20},
    {"gfx1035",         32,  65536,   false, false, true,  false, 10, 0x31014000, "",          20},
    {"gfx1036",         32,  65536,   false, false, true,  false, 10, 0x31014000, "",          20},
    {"gfx1100",         32,  65536,   true,  false, true,  false, 11, 0x31014000, "gfx11",     20},
    {"gfx1101",         32,  65536,   true,  false, true,  false, 11, 0x31014000, "gfx11",     20},
    {"gfx1102",         32,  65536,   true,  false, true,  false, 11, 0x31014000, "gfx11",     20},
    {"gfx1103",         32,  65536,   true,  false, true,  false, 11, 0x31014000, "gfx11",     20},
    {"gfx1150",         32,  65536,   true,  false, true,  false, 11, 0x31014000, "gfx11",     20},
    {"gfx1151",         32,  65536,   true,  false, true,  false, 11, 0x31014000, "gfx11",     20},
    {"gfx1152",         32,  65536,   true,  false, true,  false, 11, 0x31014000, "gfx11",     20},
    {"gfx1153",         32,  65536,   true,  false, true,  false, 11, 0x31014000, "gfx11",     20},
    {"gfx1200",         32,  65536,   true,  false, true,  false, 12, 0x31014000, "gfx12",     20},
    {"gfx1201",         32,  65536,   true,  false, true,  false, 12, 0x31014000, "gfx12",     20},
    {"gfx1250",         32,  327680,  true,  false, false, true,  12, 0x31014000, "gfx1250",   22}, // LLVM 20 lacks it
    {"gfx11-generic",   32,  65536,   true,  false, true,  false, 11, 0x31014000, "gfx11",     20},
    {"gfx12-generic",   32,  65536,   true,  false, true,  false, 12, 0x31014000, "gfx12",     20},
};
// clang-format on

} // namespace

const TargetInfo* findTarget(const std::string& target)
{
    std::string base = target.substr(0, target.find(':'));
    for(const TargetInfo& t : kTargets)
        if(base == t.name)
            return &t;
    return nullptr;
}

std::string unknownTargetError(const std::string& target)
{
    std::string known;
    for(const TargetInfo& t : kTargets)
        known += (known.empty() ? "" : ", ") + std::string(t.name);
    return "unknown target '" + target + "' (known: " + known + ")";
}

std::string parseTargetFeatures(const std::string& target,
                                std::string* processor,
                                std::string* llvmFeatures)
{
    size_t colon = target.find(':');
    std::string base = target.substr(0, colon);
    if(processor)
        *processor = base;
    if(llvmFeatures)
        llvmFeatures->clear();
    if(colon == std::string::npos)
        return {};
    // xnack and sramecc are the only AMDGPU target-id features; of this table only the gfx9 CDNA
    // parts have them. LLVM's canonical order is sramecc before xnack.
    const bool hasIdFeatures = base == "gfx906" || base == "gfx908" || base == "gfx90a"
                               || base == "gfx942" || base == "gfx950" || base == "gfx9-4-generic";
    std::string rest = target.substr(colon + 1);
    int lastRank = -1;
    size_t pos = 0;
    while(true)
    {
        size_t next = rest.find(':', pos);
        std::string f
            = rest.substr(pos, next == std::string::npos ? std::string::npos : next - pos);
        int rank = f == "sramecc+" || f == "sramecc-" ? 0 : f == "xnack+" || f == "xnack-" ? 1 : -1;
        if(rank < 0)
            return "target '" + target + "': unknown target feature '" + f
                   + "' (allowed: sramecc+/-, xnack+/-)";
        if(!hasIdFeatures)
            return "target '" + target + "': " + base + " has no '" + f.substr(0, f.size() - 1)
                   + "' target feature";
        if(rank <= lastRank)
            return "target '" + target + "': features must appear once each, sramecc before xnack";
        lastRank = rank;
        if(llvmFeatures)
            *llvmFeatures += (llvmFeatures->empty() ? "" : ",") + std::string(1, f.back())
                             + f.substr(0, f.size() - 1);
        if(next == std::string::npos)
            break;
        pos = next + 1;
    }
    return {};
}

std::optional<Val> targetFact(const std::string& target, const std::string& name)
{
    const TargetInfo* t = findTarget(target);
    if(!t)
        return std::nullopt;
    if(name == "name")
        return Val(target);
    if(name == "wave_size")
        return Val(int64_t(t->waveSize));
    if(name == "lds_bytes")
        return Val(t->ldsBytes);
    if(name == "is_rdna")
        return Val(t->isRdna);
    if(name == "is_cdna")
        return Val(t->isCdna);
    if(name == "has_wmma")
        return Val(t->hasWmma);
    if(name == "gfx_major")
        return Val(t->gfxMajor);
    if(name == "has_mfma")
        return Val(t->hasMfma);
    if(name == "buffer_rsrc_word3")
        return Val(t->bufferRsrcWord3);
    if(name == "wmma_layout")
        return Val(std::string(t->wmmaLayout));
    return std::nullopt;
}

std::string resolveKnobs(const Descriptor& d,
                         const KnobValues& given,
                         const std::string& target,
                         KnobValues& out)
{
    out.clear();
    if(!findTarget(target))
        return unknownTargetError(target);
    if(auto e = parseTargetFeatures(target); !e.empty())
        return e;
    for(const auto& [name, v] : given)
        if(!d.knob(name))
            return "unknown knob '" + name + "' (descriptor '" + d.name + "' declares: " + [&] {
                std::string s;
                for(const Knob& k : d.knobs)
                    s += (s.empty() ? "" : ", ") + k.name;
                return s;
            }() + ")";
    for(const Knob& k : d.knobs)
    {
        auto it = given.find(k.name);
        if(it != given.end())
            out[k.name] = it->second;
        else if(k.def)
            out[k.name] = *k.def;
        else
            return "knob '" + k.name + "' has no value and no default";
        if(auto e = k.checkValue(out[k.name]); !e.empty())
            return e;
    }
    Expr::Env env = d.withLets([&](const std::string& n) -> std::optional<Val> {
        if(auto it = out.find(n); it != out.end())
            return it->second;
        if(n.rfind("target.", 0) == 0)
            return targetFact(target, n.substr(7));
        return std::nullopt;
    });
    for(const Expr& c : d.constraints)
    {
        std::string err;
        auto v = c.eval(env, err);
        if(!v)
            return "constraint '" + c.text() + "': " + err;
        if(!std::holds_alternative<bool>(*v))
            return "constraint '" + c.text() + "' is not boolean";
        if(!std::get<bool>(*v))
            return "constraint violated: " + c.text() + "  (knobs: " + knobsJson(out) + ", target "
                   + target + ")";
    }
    return {};
}

std::string expandTemplate(const std::string& tmpl, const KnobValues& knobs, std::string& err)
{
    std::string out;
    size_t pos = 0;
    while(pos < tmpl.size())
    {
        size_t s = tmpl.find("${", pos);
        if(s == std::string::npos)
        {
            out += tmpl.substr(pos);
            break;
        }
        size_t e = tmpl.find('}', s);
        if(e == std::string::npos)
        {
            err = "unterminated ${ in '" + tmpl + "'";
            return {};
        }
        out += tmpl.substr(pos, s - pos);
        std::string name = tmpl.substr(s + 2, e - s - 2);
        auto it = knobs.find(name);
        if(it == knobs.end())
        {
            err = "type '" + tmpl + "' references unknown knob '" + name + "'";
            return {};
        }
        if(auto* str = std::get_if<std::string>(&it->second))
            out += *str;
        else
            out += valStr(it->second);
        pos = e + 1;
    }
    return out;
}

std::string knobsJson(const KnobValues& k)
{
    json j = json::object();
    for(const auto& [n, v] : k)
    {
        if(auto* i = std::get_if<int64_t>(&v))
            j[n] = *i;
        else if(auto* b = std::get_if<bool>(&v))
            j[n] = *b;
        else
            j[n] = std::get<std::string>(v);
    }
    return j.dump();
}

std::string parseKernelFile(const std::string& text, KernelFile& out)
{
    std::istringstream in(text);
    std::string line;
    int lineNo = 0;
    bool inCode = false;
    std::vector<std::string> codeLines;
    while(std::getline(in, line))
    {
        ++lineNo;
        if(inCode)
        {
            codeLines.push_back(line);
            continue;
        }
        std::string t = line;
        t.erase(0, t.find_first_not_of(" \t"));
        if(t.empty() || t[0] == '#')
            continue;
        size_t colon = t.find(':');
        if(colon == std::string::npos)
            return "kernel file line " + std::to_string(lineNo)
                   + ": expected 'key: value' or 'code:'";
        std::string key = t.substr(0, colon);
        std::string val = t.substr(colon + 1);
        val.erase(0, val.find_first_not_of(" \t"));
        while(!val.empty() && (val.back() == ' ' || val.back() == '\r'))
            val.pop_back();
        if(key == "code")
        {
            inCode = true;
            out.codeFirstLine = lineNo + 1;
            if(!val.empty() && val != "|")
                return "kernel file line " + std::to_string(lineNo)
                       + ": put code on the lines after 'code:'";
            continue;
        }
        out.header[key] = val;
    }
    if(!inCode)
        return "kernel file has no 'code:' section";
    // Remove the common indentation so the code block can be indented under 'code:'.
    size_t indent = std::string::npos;
    for(const std::string& l : codeLines)
    {
        size_t p = l.find_first_not_of(" \t");
        if(p != std::string::npos)
            indent = std::min(indent, p);
    }
    if(indent == std::string::npos)
        indent = 0;
    for(const std::string& l : codeLines)
        out.code += (l.size() > indent ? l.substr(indent) : std::string()) + "\n";
    return {};
}

} // namespace jitkc::desc
