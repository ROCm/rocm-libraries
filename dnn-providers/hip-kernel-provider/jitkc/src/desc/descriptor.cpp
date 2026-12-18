// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "desc/descriptor.h"

#include "core/immortal.h"
#include "core/input_limits.h"
#include "core/portable_math.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <unordered_map>

namespace jitkc::desc
{

using json = nlohmann::json;

const Knob* Descriptor::knob(const std::string& name) const
{
    for(const Knob& k : knobs)
    {
        if(k.name == name)
        {
            return &k;
        }
    }
    return nullptr;
}

const LetDecl* Descriptor::let(const std::string& name) const
{
    for(const LetDecl& l : lets)
    {
        if(l.name == name)
        {
            return &l;
        }
    }
    return nullptr;
}

std::vector<std::string> Descriptor::baseNames(const Expr& e) const
{
    std::vector<std::string> out;
    std::vector<std::string> todo = e.names();
    std::set<std::string> seen;
    while(!todo.empty())
    {
        const std::string n = todo.back();
        todo.pop_back();
        if(!seen.insert(n).second)
        {
            continue;
        }
        if(const LetDecl* l = let(n))
        {
            for(const std::string& m : l->expr.names())
            {
                todo.push_back(m);
            }
            continue;
        }
        out.push_back(n);
    }
    return out;
}

namespace
{

// Evaluates lets on demand over a base environment. Lets are acyclic in a parsed descriptor; the
// depth bound keeps a corrupt metadata file from recursing without end. A let's value (or its
// absence: it reads a name the environment lacks) depends only on the environment, so each let is
// evaluated once per environment however many expressions (or other lets) read it. memo false: the
// base's values change between reads (the knob-space walk binds its axes in place), so a let is
// evaluated on every read.
template <class Lookup>
Expr::Env letEnv(Expr::Env base, Lookup lookup, bool memo = true)
{
    const auto depth = std::make_shared<int>(0);
    const auto known = std::make_shared<std::unordered_map<std::string, std::optional<Val>>>();
    const auto self = std::make_shared<Expr::Env>();
    const std::weak_ptr<Expr::Env> weak
        = self; // the returned wrapper owns `self`: no reference cycle
    *self = [base = std::move(base), lookup = std::move(lookup), depth, known, memo, weak](
                const std::string& n) -> std::optional<Val> {
        if(auto v = base(n))
        {
            return v;
        }
        if(const auto it = known->find(n); memo && it != known->end())
        {
            return it->second;
        }
        const Expr* e = lookup(n);
        const auto env = weak.lock();
        if(!e || !env || *depth > 64)
        {
            return std::nullopt;
        }
        ++*depth;
        std::string err;
        auto v = e->eval(*env, err);
        --*depth;
        if(memo)
        {
            known->emplace(n, v);
        }
        return v;
    };
    return [self](const std::string& n) { return (*self)(n); };
}

} // namespace

bool isContainedRelativePath(const std::string& path)
{
    if(path.empty() || path[0] == '/' || path[0] == '\\')
    {
        return false;
    }
    if(path.size() >= 2 && path[1] == ':')
    {
        return false; // a drive: "C:x" is relative to that drive's current directory
    }
    size_t start = 0;
    while(start <= path.size())
    {
        size_t end = path.find_first_of("/\\", start);
        if(end == std::string::npos)
        {
            end = path.size();
        }
        if(path.compare(start, end - start, "..") == 0)
        {
            return false;
        }
        start = end + 1;
    }
    return true;
}

Expr::Env Descriptor::withLets(Expr::Env base, bool memo) const
{
    if(lets.empty())
    {
        return base;
    }
    // The lets are read in place (no copy): the environment, like the base it wraps, must not outlive
    // the descriptor.
    const std::vector<LetDecl>* ls = &lets;
    return letEnv(
        std::move(base),
        [ls](const std::string& n) -> const Expr* {
            for(const LetDecl& l : *ls)
            {
                if(l.name == n)
                {
                    return &l.expr;
                }
            }
            return nullptr;
        },
        memo);
}

std::shared_ptr<const ParsedLets> parseLetTexts(
    const std::shared_ptr<const std::vector<std::pair<std::string, std::string>>>& lets)
{
    auto parsed = std::make_shared<ParsedLets>();
    if(lets)
    {
        for(const auto& [n, text] : *lets)
        {
            std::string err;
            if(auto e = parseCached(text, err))
            {
                parsed->emplace_back(n, std::move(e));
            }
        }
    }
    return parsed;
}

Expr::Env withParsedLets(Expr::Env base, const std::shared_ptr<const ParsedLets>& lets)
{
    if(!lets || lets->empty())
    {
        return base;
    }
    return letEnv(std::move(base), [lets](const std::string& n) -> const Expr* {
        for(const auto& [name, e] : *lets)
        {
            if(name == n)
            {
                return e.get();
            }
        }
        return nullptr;
    });
}

Expr::Env withLetTexts(
    Expr::Env base,
    const std::shared_ptr<const std::vector<std::pair<std::string, std::string>>>& lets)
{
    if(!lets || lets->empty())
    {
        return base;
    }
    return withParsedLets(std::move(base), parseLetTexts(lets));
}

namespace
{

struct ExprCache
{
    std::mutex m;
    std::unordered_map<std::string, std::shared_ptr<const Expr>> map;
};
// Never destroyed (descriptors may be evaluated during exit), emptied when the library unloads
// (core/immortal.h).
Immortal<ExprCache> gExprCache;
void releaseExprCache()
{
    if(ExprCache* c = gExprCache.created())
    {
        const std::lock_guard<std::mutex> l(c->m);
        c->map = {}; // assigning frees the buckets too; clear() keeps them
    }
}
const ReleaseAtUnload gReleaseExprCache(&releaseExprCache);

} // namespace

std::shared_ptr<const Expr> parseCached(const std::string& text, std::string& err)
{
    ExprCache& c = gExprCache.get();
    {
        const std::lock_guard<std::mutex> l(c.m);
        if(const auto it = c.map.find(text); it != c.map.end())
        {
            return it->second;
        }
    }
    auto e = Expr::parse(text, err);
    if(!e)
    {
        return nullptr;
    }
    auto p = std::make_shared<const Expr>(std::move(*e));
    const std::lock_guard<std::mutex> l(c.m);
    if(c.map.size() > 65536)
    {
        c.map.clear(); // a bound for long-lived processes that load many descriptors
    }
    c.map.emplace(text, p);
    return p;
}

bool Descriptor::isRuntimeName(const std::string& n) const
{
    for(const ParamDecl& p : params)
    {
        if(p.name == n)
        {
            return true;
        }
        for(const ParamFieldDecl& f : p.fields)
        {
            if(f.name == n)
            {
                return true;
            }
        }
    }
    return false;
}

std::string Knob::checkValue(const Val& v) const
{
    switch(kind)
    {
    case Kind::BOOL:
        if(!std::holds_alternative<bool>(v))
        {
            return "knob '" + name + "' expects a bool, got " + valStr(v);
        }
        return {};
    case Kind::ENUM:
        if(!std::holds_alternative<std::string>(v))
        {
            return "knob '" + name + "' expects one of its enum strings, got " + valStr(v);
        }
        break;
    case Kind::INT:
        if(!std::holds_alternative<int64_t>(v))
        {
            return "knob '" + name + "' expects an integer, got " + valStr(v);
        }
        break;
    }
    if(!values.empty())
    {
        for(const Val& x : values)
        {
            if(x == v)
            {
                return {};
            }
        }
        std::string dom;
        for(const Val& x : values)
        {
            dom += (dom.empty() ? "" : ", ") + valStr(x);
        }
        return "knob '" + name + "' = " + valStr(v) + " is not in its domain {" + dom + "}";
    }
    if(kind == Kind::INT)
    {
        const int64_t i = std::get<int64_t>(v);
        if(lo && i < *lo)
        {
            return "knob '" + name + "' = " + std::to_string(i) + " is below its minimum "
                   + std::to_string(*lo);
        }
        if(hi && i > *hi)
        {
            return "knob '" + name + "' = " + std::to_string(i) + " is above its maximum "
                   + std::to_string(*hi);
        }
        if(step > 1 && !jitkc::congruent(i, lo.value_or(0), step))
        {
            return "knob '" + name + "' = " + std::to_string(i) + " is not on its step "
                   + std::to_string(step);
        }
        if(pow2 && (i <= 0 || (i & (i - 1)) != 0))
        {
            return "knob '" + name + "' = " + std::to_string(i) + " must be a power of two";
        }
    }
    return {};
}

std::vector<Val> Knob::enumerate(size_t maxCount) const
{
    if(!values.empty())
    {
        return values;
    }
    if(kind == Kind::BOOL)
    {
        return {Val(false), Val(true)};
    }
    std::vector<Val> out;
    if(kind != Kind::INT || !lo || !hi)
    {
        return out;
    }
    // Bounded walk: a range like [1, 2^62] with pow2 holds few values but spans 2^62 steps, so
    // pow2 ranges walk the powers of two, and every walk stops after a fixed number of probes.
    const int64_t st = std::max<int64_t>(step, 1);
    size_t probes = 0;
    for(int64_t i = *lo; i <= *hi && out.size() < maxCount && probes < (size_t(1) << 20); ++probes)
    {
        if(checkValue(Val(i)).empty())
        {
            out.emplace_back(i);
        }
        int64_t next;
        if(pow2 && st == 1 && i > 0)
        {
            next = int64_t(1) << std::min(
                       62, 64 - std::countl_zero(static_cast<uint64_t>(i))); // next power of two
        }
        else if(jitkc::addOverflow(i, st, &next))
        {
            break;
        }
        if(next <= i)
        {
            break;
        }
        i = next;
    }
    return out;
}

static std::optional<Val> jsonToVal(const json& j)
{
    if(j.is_boolean())
    {
        return Val(j.get<bool>());
    }
    if(j.is_number_integer())
    {
        return Val(j.get<int64_t>());
    }
    if(j.is_string())
    {
        return Val(j.get<std::string>());
    }
    return std::nullopt;
}

static std::string parseExpr(const json& j, const std::string& where, Expr& out)
{
    std::string text;
    if(j.is_string())
    {
        text = j.get<std::string>();
    }
    else if(j.is_number_integer())
    {
        text = std::to_string(j.get<int64_t>());
    }
    else if(j.is_boolean())
    {
        text = j.get<bool>() ? "true" : "false";
    }
    else
    {
        return where + ": expected an expression string";
    }
    std::string err;
    auto e = Expr::parse(text, err);
    if(!e)
    {
        return where + ": " + err + " in '" + text + "'";
    }
    out = *e;
    return {};
}

// Rejects keys a descriptor section does not define (a misspelt "aplicability" is silently
// ignored otherwise). Returns the diagnostic, or "".
static std::string
    checkKeys(const json& obj, std::initializer_list<const char*> allowed, const std::string& where)
{
    if(!obj.is_object())
    {
        return {};
    }
    for(const auto& item : obj.items())
    {
        bool known = false;
        for(const char* a : allowed)
        {
            known |= item.key() == a;
        }
        if(known)
        {
            continue;
        }
        std::string msg = "descriptor: unknown key '" + item.key();
        msg += "' in ";
        msg += where;
        msg += " (known: ";
        const char* sep = "";
        for(const char* a : allowed)
        {
            msg += sep;
            msg += a;
            sep = ", ";
        }
        msg += ')';
        return msg;
    }
    return {};
}

static bool isIdentifier(const std::string& s)
{
    if(s.empty() || ((std::isalpha(static_cast<unsigned char>(s[0])) == 0) && s[0] != '_'))
    {
        return false;
    }
    for(const char c : s)
    {
        if((std::isalnum(static_cast<unsigned char>(c)) == 0) && c != '_')
        {
            return false;
        }
    }
    return true;
}

static bool isTargetFactName(const std::string& n)
{
    return n.starts_with("target.") && targetFact("gfx1151", n.substr(7)).has_value();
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
    {
        if(!d.isRuntimeName(n) && (d.knob(n) == nullptr) && (!letNames.contains(n))
           && !isTargetFactName(n))
        {
            return n;
        }
    }
    return {};
}

// "let": {"name": "expression" | {"expr": "...", "kernel": "i32" | "i64", "doc": "..."}, ...}. Names are
// new identifiers; expressions read params, knobs, target facts and other lets, without a cycle. Stored so
// that each let follows those it reads. "kernel" makes the let a kernel argument of that type, evaluated
// by the host when the arguments are packed and read in kernel code with jitkc.let("name").
static std::string parseLets(const json& j, Descriptor& d)
{
    if(!j.contains("let"))
    {
        return {};
    }
    const json& lj = j["let"];
    if(!lj.is_object())
    {
        return "descriptor: let must be an object of name: expression (or {expr, kernel, doc})";
    }
    std::vector<LetDecl> pending;
    std::set<std::string> names;
    for(const auto& item : lj.items())
    {
        const std::string& n = item.key();
        if(!isIdentifier(n))
        {
            return "descriptor: let name '" + n + "' is not an identifier";
        }
        if(d.isRuntimeName(n) || (d.knob(n) != nullptr))
        {
            return "descriptor: let '" + n + "' is also a param or knob";
        }
        LetDecl l{.name = n, .expr = {}};
        json text = item.value();
        if(text.is_object())
        {
            if(auto e = checkKeys(text, {"expr", "kernel", "doc"}, "let '" + n + "'"); !e.empty())
            {
                return e;
            }
            if(!text.contains("expr"))
            {
                return "descriptor: let '" + n + "' needs expr";
            }
            if(text.contains("kernel"))
            {
                const json& kt = text["kernel"];
                if(!kt.is_string() || (kt != "i32" && kt != "i64"))
                {
                    return "descriptor: let '" + n + R"(' kernel must be "i32" or "i64")";
                }
                l.kernelType = kt.get<std::string>();
            }
            text = text["expr"];
        }
        if(const auto e = parseExpr(text, "let '" + n + "'", l.expr); !e.empty())
        {
            return "descriptor: " + e;
        }
        pending.push_back(l);
        names.insert(n);
    }
    for(const LetDecl& l : pending)
    {
        if(const auto u = unknownNameIn(d, l.expr, names); !u.empty())
        {
            return "descriptor: let '" + l.name + "' reads unknown name '" + u
                   + "' (a let reads params, knobs, target facts and other lets)";
        }
    }
    // Order by dependency; whatever cannot be placed is on a cycle.
    std::set<std::string> placed;
    while(!pending.empty())
    {
        const size_t before = pending.size();
        for(auto it = pending.begin(); it != pending.end();)
        {
            bool ready = true;
            for(const std::string& n : it->expr.names())
            {
                ready &= (!names.contains(n)) || (placed.contains(n));
            }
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
        {
            return "descriptor: let '" + pending.front().name + "' depends on itself";
        }
    }
    return {};
}

// "tensor": {"dims": [...], "strides": [...]} on a pointer param.
static std::string parseTensor(const json& tj, const Descriptor& d, ParamDecl& p)
{
    const std::string where = "param '" + p.name + "' tensor";
    if(!tj.is_object())
    {
        return "descriptor: " + where + " must be an object with dims (and strides)";
    }
    if(auto e = checkKeys(tj, {"dims", "strides", "doc"}, where); !e.empty())
    {
        return e;
    }
    std::set<std::string> letNames;
    for(const LetDecl& l : d.lets)
    {
        letNames.insert(l.name);
    }
    TensorDecl t;
    for(const char* key : {"dims", "strides"})
    {
        if(!tj.contains(key))
        {
            continue;
        }
        const json& arr = tj[key];
        if(!arr.is_array() || arr.empty())
        {
            return "descriptor: " + where + "." + key + " must be a non-empty list of expressions";
        }
        std::vector<Expr>* out = std::string(key) == "dims" ? &t.dims : &t.strides;
        for(const json& x : arr)
        {
            Expr e;
            if(const auto err = parseExpr(x, where + "." + key, e); !err.empty())
            {
                return "descriptor: " + err;
            }
            if(const auto u = unknownNameIn(d, e, letNames); !u.empty())
            {
                std::string msg = "descriptor: " + where + "." + key + " '";
                msg += e.text();
                msg += "' reads unknown name '";
                msg += u;
                msg += '\'';
                return msg;
            }
            out->push_back(e);
        }
    }
    if(t.dims.empty())
    {
        return "descriptor: " + where + " needs dims";
    }
    if(!t.strides.empty() && t.strides.size() != t.dims.size())
    {
        return "descriptor: " + where + " has " + std::to_string(t.dims.size()) + " dims but "
               + std::to_string(t.strides.size()) + " strides";
    }
    p.tensor = t;
    return {};
}

// "op": {"name": "...", "bind": {kernel name: role expression}, "require": [...], "doc": "..."}.
static std::string parseOp(const json& j, Descriptor& d)
{
    if(!j.contains("op"))
    {
        return {};
    }
    const json& oj = j["op"];
    if(!oj.is_object())
    {
        return "descriptor: op must be an object with a name";
    }
    if(auto e = checkKeys(oj, {"name", "bind", "require", "doc"}, "op"); !e.empty())
    {
        return e;
    }
    OpBinding op;
    op.name = oj.value("name", "");
    op.doc = oj.value("doc", "");
    if(!isIdentifier(op.name))
    {
        return "descriptor: op needs a name (an identifier naming the operation)";
    }
    if(oj.contains("bind"))
    {
        if(!oj["bind"].is_object())
        {
            return "descriptor: op.bind must be an object of kernel name: role expression";
        }
        for(const auto& item : oj["bind"].items())
        {
            const std::string& n = item.key();
            const ParamDecl* param = nullptr;
            for(const ParamDecl& p : d.params)
            {
                if(p.name == n)
                {
                    param = &p;
                }
            }
            if((param != nullptr) && param->isStruct())
            {
                return "descriptor: op.bind names struct param '" + n + "'; bind its fields";
            }
            if(!d.isRuntimeName(n) && (d.knob(n) == nullptr))
            {
                return "descriptor: op.bind names '" + n
                       + "', which is not a param, struct field or knob of the kernel";
            }
            Expr e;
            if(const auto err = parseExpr(item.value(), "op.bind '" + n + "'", e); !err.empty())
            {
                return "descriptor: " + err;
            }
            op.bind.emplace_back(n, e);
        }
    }
    for(const json& r : oj.value("require", json::array()))
    {
        Expr e;
        if(const auto err = parseExpr(r, "op.require", e); !err.empty())
        {
            return "descriptor: " + err;
        }
        op.require.push_back(e);
    }
    d.op = op;
    return {};
}

static std::string parseDescriptorJson(const std::string& text, Descriptor& d)
{
    if(auto err = jsonNestingError(text, "the document"); !err.empty())
    {
        return "descriptor: " + err;
    }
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
    {
        return "descriptor: the document must be a JSON object";
    }
    d.schema = j.value("schema", "");
    if(d.schema != "jitkc.descriptor/v0")
    {
        return R"(descriptor: schema must be "jitkc.descriptor/v0" (got ")" + d.schema + "\")";
    }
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
    {
        return e;
    }
    // The hipdnn section is read by `jitkc hipdnn` only, but a misspelt key ("behaviour_notes") would be
    // silently ignored there, so every load checks its keys (kb/language/descriptor.md, `hipdnn`).
    if(const auto hd = j.find("hipdnn"); hd != j.end())
    {
        if(!hd->is_object())
        {
            return "descriptor: hipdnn must be an object";
        }
        if(auto e = checkKeys(*hd,
                              {"engine",
                               "symbols",
                               "sdk_version",
                               "metadata_knobs",
                               "catalog",
                               "behavior_notes",
                               "numerical_notes",
                               "auxiliaries",
                               "revision",
                               "doc"},
                              "hipdnn");
           !e.empty())
        {
            return e;
        }
        // hipdnn.revision: the UED's content revision (RFC 0019 Section 8.1), "major.minor" with 1-9 digits each
        // as hipDNN's descriptor loader parses it; a kernel or catalog change bumps it while the UED id stays.
        if(const auto rev = hd->find("revision"); rev != hd->end())
        {
            const auto digits = [](const std::string& s) {
                return !s.empty() && s.size() <= 9
                       && std::all_of(s.begin(), s.end(), [](unsigned char c) {
                              return std::isdigit(c) != 0;
                          });
            };
            const std::string r = rev->is_string() ? rev->get<std::string>() : std::string();
            const auto dot = r.find('.');
            if(!rev->is_string() || dot == std::string::npos || !digits(r.substr(0, dot))
               || !digits(r.substr(dot + 1)))
            {
                return "descriptor: hipdnn.revision must be a string \"major.minor\" (1-9 digits "
                       "each), got "
                       + rev->dump();
            }
        }
        if(const auto sym = hd->find("symbols"); sym != hd->end())
        {
            if(auto e = checkKeys(
                   *sym, {"graph_match", "kernel_match", "score", "dispatch"}, "hipdnn.symbols");
               !e.empty())
            {
                return e;
            }
        }
    }
    d.name = j.value("name", "");
    if(d.name.empty())
    {
        return "descriptor: missing name";
    }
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
        {
            return e;
        }
        if(p.contains("fields"))
        {
            if(pd.typeTemplate.empty())
            {
                pd.typeTemplate = "struct";
            }
            if(pd.typeTemplate != "struct" || !p["fields"].is_array() || p["fields"].empty())
            {
                return "descriptor: param '" + pd.name
                       + "' with fields must have type \"struct\" and a non-empty field list";
            }
            for(const json& f : p["fields"])
            {
                if(auto e = checkKeys(f, {"name", "type", "doc"}, "a field of '" + pd.name + "'");
                   !e.empty())
                {
                    return e;
                }
                ParamFieldDecl fd;
                fd.name = f.value("name", "");
                fd.typeTemplate = f.value("type", "");
                fd.doc = f.value("doc", "");
                if(fd.name.empty() || fd.typeTemplate.empty())
                {
                    return "descriptor: every field of struct param '" + pd.name
                           + "' needs a name and a type";
                }
                pd.fields.push_back(fd);
            }
        }
        else if(pd.typeTemplate == "struct")
        {
            return "descriptor: struct param '" + pd.name + "' needs fields";
        }
        if(pd.name.empty() || pd.typeTemplate.empty())
        {
            return "descriptor: every param needs a name and a type";
        }
        pd.attrs.noalias = p.value("noalias", false);
        pd.attrs.readonly = p.value("readonly", false);
        pd.attrs.writeonly = p.value("writeonly", false);
        const int64_t align = p.value("align", int64_t(0));
        if(align < 0 || align > (int64_t(1) << 16) || (align & (align - 1)) != 0)
        {
            return "descriptor: param '" + pd.name + "' align must be a power of two <= 65536";
        }
        pd.attrs.align = static_cast<uint32_t>(align);
        pd.doc = p.value("doc", "");
        pd.hostOnly = p.value("host_only", false);
        if(pd.hostOnly
           && (pd.isStruct() || !ir::parseType(pd.typeTemplate)
               || !ir::parseType(pd.typeTemplate)->isScalar()))
        {
            return "descriptor: host_only param '" + pd.name + "' must be a scalar";
        }
        for(const json& f : p.value("facts", json::array()))
        {
            Expr e;
            if(const auto err = parseExpr(f, "param '" + pd.name + "' fact", e); !err.empty())
            {
                return "descriptor: " + err;
            }
            pd.facts.push_back(e);
        }
        std::vector<std::string> newNames{pd.name};
        for(const ParamFieldDecl& f : pd.fields)
        {
            newNames.push_back(f.name);
        }
        for(size_t i = 0; i < newNames.size(); ++i)
        {
            for(size_t k = 0; k < i; ++k)
            {
                if(newNames[k] == newNames[i])
                {
                    return "descriptor: duplicate param or field '" + newNames[i] + "'";
                }
            }
            for(const ParamDecl& prev : d.params)
            {
                if(prev.name == newNames[i])
                {
                    return "descriptor: duplicate param '" + newNames[i] + "'";
                }
                for(const ParamFieldDecl& f : prev.fields)
                {
                    if(f.name == newNames[i])
                    {
                        return "descriptor: duplicate param or field '" + newNames[i] + "'";
                    }
                }
            }
        }
        if(p.contains("tensor"))
        {
            if(pd.isStruct() || pd.hostOnly || !pd.typeTemplate.starts_with("ptr<"))
            {
                return "descriptor: param '" + pd.name
                       + "' has a tensor section but is not a pointer; only pointer params "
                         "address tensors";
            }
            tensorJson.emplace_back(d.params.size(), p["tensor"]);
        }
        d.params.push_back(pd);
    }

    for(const json& kj : j.value("knobs", json::array()))
    {
        Knob k;
        k.name = kj.value("name", "");
        if(k.name.empty())
        {
            return "descriptor: every knob needs a name";
        }
        if(auto e = checkKeys(
               kj,
               {"name", "type", "role", "doc", "values", "range", "step", "pow2", "default"},
               "knob '" + k.name + "'");
           !e.empty())
        {
            return e;
        }
        const std::string type = kj.value("type", "int");
        if(type == "enum")
        {
            k.kind = Knob::Kind::ENUM;
        }
        else if(type == "bool")
        {
            k.kind = Knob::Kind::BOOL;
        }
        else if(type == "int")
        {
            k.kind = Knob::Kind::INT;
        }
        else
        {
            return "descriptor: knob '" + k.name + "' type must be int, enum or bool";
        }
        const std::string role = kj.value("role", "tuning");
        if(role == "semantic")
        {
            k.role = Knob::Role::SEMANTIC;
        }
        else if(role == "bucket")
        {
            k.role = Knob::Role::BUCKET;
        }
        else
        {
            k.role = Knob::Role::TUNING;
        }
        k.doc = kj.value("doc", "");
        for(const json& v : kj.value("values", json::array()))
        {
            auto x = jsonToVal(v);
            if(!x)
            {
                return "descriptor: knob '" + k.name
                       + "' has a value that is not int, bool or string";
            }
            k.values.push_back(*x);
        }
        if(kj.contains("range"))
        {
            const json& r = kj["range"];
            if(!r.is_array() || r.size() != 2)
            {
                return "descriptor: knob '" + k.name + "' range must be [lo, hi]";
            }
            k.lo = r[0].get<int64_t>();
            k.hi = r[1].get<int64_t>();
            if(*k.lo > *k.hi)
            {
                return "descriptor: knob '" + k.name + "' range [lo, hi] has lo > hi";
            }
        }
        k.step = kj.value("step", int64_t(1));
        if(k.step < 1)
        {
            return "descriptor: knob '" + k.name + "' step must be >= 1";
        }
        k.pow2 = kj.value("pow2", false);
        if(kj.contains("default"))
        {
            k.def = jsonToVal(kj["default"]);
        }
        if(k.kind == Knob::Kind::ENUM && k.values.empty())
        {
            return "descriptor: enum knob '" + k.name + "' needs values";
        }
        if(k.def)
        {
            if(const auto e = k.checkValue(*k.def); !e.empty())
            {
                return "descriptor: default of " + e;
            }
        }
        if(d.isRuntimeName(k.name))
        {
            return "descriptor: '" + k.name + "' is both a param and a knob";
        }
        d.knobs.push_back(k);
    }

    const auto exprList = [&](const char* key, std::vector<Expr>& out) -> std::string {
        for(const json& e : j.value(key, json::array()))
        {
            Expr x;
            if(const auto err = parseExpr(e, key, x); !err.empty())
            {
                return "descriptor: " + err;
            }
            out.push_back(x);
        }
        return {};
    };
    if(auto e = exprList("constraints", d.constraints); !e.empty())
    {
        return e;
    }
    if(auto e = exprList("applicability", d.applicability); !e.empty())
    {
        return e;
    }

    if(j.contains("std"))
    {
        const json& sp = j["std"];
        std::string v;
        if(sp.is_string())
        {
            v = sp.get<std::string>();
        }
        else if(sp.is_number_unsigned())
        {
            v = std::to_string(sp.get<uint64_t>());
        }
        bool digits = !v.empty() && v.size() <= 4;
        for(const char c : v)
        {
            digits &= c >= '0' && c <= '9';
        }
        if(!digits)
        {
            return "descriptor: \"std\" must be the jitkc-std major version the kernel is written "
                   "against, e.g. \"std\": \"1\"";
        }
        d.stdPin = std::to_string(std::stoul(v));
    }
    if(j.contains("module_paths"))
    {
        const json& mp = j["module_paths"];
        if(!mp.is_array())
        {
            return "descriptor: module_paths must be an array of directory paths (relative to the "
                   "descriptor)";
        }
        for(const json& p : mp)
        {
            if(!p.is_string() || p.get<std::string>().empty())
            {
                return "descriptor: module_paths entries must be non-empty strings";
            }
            // The rule "kernel" follows: a root stays inside the descriptor's directory, so a descriptor
            // cannot make the compiler read files elsewhere. Roots outside it come from the host (context
            // module paths, jitkc --module-path).
            const std::string& s = p.get_ref<const std::string&>();
            if(!isContainedRelativePath(s))
            {
                return "descriptor: module_paths entry '" + s
                       + "' must be a relative path inside the descriptor's directory (no absolute "
                         "path, drive or '..'); pass other roots as context module paths";
            }
            d.modulePaths.push_back(s);
        }
    }

    json launch = j.value("launch", json::object());
    if(auto e = checkKeys(launch, {"workgroup", "grid", "dynamic_lds"}, "launch"); !e.empty())
    {
        return e;
    }
    if(j.contains("fusion") && j["fusion"].is_object())
    {
        const json& fz = j["fusion"];
        if(auto e = checkKeys(fz, {"prologues", "epilogues"}, "fusion"); !e.empty())
        {
            return e;
        }
        for(const char* kind : {"prologues", "epilogues"})
        {
            for(const json& h : fz.value(kind, json::array()))
            {
                if(auto e = checkKeys(h,
                                      {"name", "param", "coords", "vector_axis", "compute", "doc"},
                                      std::string("fusion.") + kind);
                   !e.empty())
                {
                    return e;
                }
            }
        }
    }
    const auto dims = [&](const char* key, std::array<Expr, 3>& out) -> std::string {
        json arr = launch.value(key, json::array({1, 1, 1}));
        if(!arr.is_array() || arr.empty() || arr.size() > 3)
        {
            return std::string("descriptor: launch.") + key + " must be a list of 1-3 expressions";
        }
        for(size_t i = 0; i < 3; ++i)
        {
            const json item = i < arr.size() ? arr[i] : json(1);
            if(const auto e = parseExpr(item, std::string("launch.") + key, out[i]); !e.empty())
            {
                return "descriptor: " + e;
            }
        }
        return {};
    };
    if(auto e = dims("workgroup", d.launch.workgroup); !e.empty())
    {
        return e;
    }
    if(auto e = dims("grid", d.launch.grid); !e.empty())
    {
        return e;
    }
    if(launch.contains("dynamic_lds"))
    {
        Expr x;
        if(const auto e = parseExpr(launch["dynamic_lds"], "launch.dynamic_lds", x); !e.empty())
        {
            return "descriptor: " + e;
        }
        d.launch.dynamicLds = x;
    }
    if(auto e = parseLets(j, d); !e.empty())
    {
        return e;
    }
    for(auto& [index, tj] : tensorJson)
    {
        if(auto e = parseTensor(tj, d, d.params[index]); !e.empty())
        {
            return e;
        }
    }
    if(auto e = parseOp(j, d); !e.empty())
    {
        return e;
    }
    // Workgroup sizes are baked into the code object, so they may only depend on knobs and target
    // facts (a let they read included).
    for(const Expr& e : d.launch.workgroup)
    {
        for(const std::string& n : d.baseNames(e))
        {
            if(d.isRuntimeName(n))
            {
                return "descriptor: launch.workgroup uses param '" + n
                       + "'; it may only use knobs and target facts";
            }
        }
    }
    for(const Expr& e : d.constraints)
    {
        for(const std::string& n : d.baseNames(e))
        {
            if(d.isRuntimeName(n))
            {
                return "descriptor: constraint '" + e.text() + "' uses param '" + n
                       + "'; constraints are knob/target-only, put problem checks in applicability";
            }
        }
    }
    return {};
}

namespace
{

// One row per supported target. Wave size is the compiler default (RDNA and gfx1250 run wave32).
// LDS is the per-workgroup allocation limit. Sources: LLVM AMDGPUUsage processor table; the gfx1250
// row (wave32 WMMA, 320 KB LDS) is derived from rocKE platform/python/rocke/core/arch/data/arch_specs.json.
// is_cdna is the gfx9 CDNA ISA family (wave64, MFMA, AGPRs); is_rdna the consumer RDNA family (gfx10-gfx12).
// gfx1250 is neither: a datacenter GPU (MI455X class) from the converging RDNA / CDNA line, not a continuation of
// gfx942 / gfx950. Its ISA heritage is gfx12 (wave32, WMMA, gfx12-style split wait counters and encodings), so gfx12
// code paths are its natural starting point; its resources are datacenter-scale (320 KiB LDS a workgroup, up to
// 1024 VGPRs a wave, HIP reports CUs not WGPs, many units), so consumer-RDNA sizing rules (256-VGPR waves,
// 64 KiB LDS, WGP units) must not reach it. A gfx1250 rule keys on wmma_layout "gfx1250", wave_size, lds_bytes or
// the std.target facts.
// Generic targets carry the facts every member of the family shares. gfx is the ISA major
// generation (gfx9 / gfx10 / gfx11 / gfx12). wmma layout is the WMMA operand/result lane layout family:
// gfx11 (RDNA3/3.5: A/B lanes 16-31 replicate lanes 0-15, result row 2r + lane/16), gfx12 (RDNA4:
// lanes 16-31 hold the second K half, result row r + 8 * (lane/16)), gfx1250 (its own atoms), or
// "" without WMMA. The intrinsic operand types differ too, so a kernel for one layout does not lower
// on another.
// clang-format off
constexpr auto TARGETS = std::to_array<TargetInfo>({
    // Buffer resource DWORD3: 0x00027000 on gfx9 (CDNA), 0x31014000 on gfx10.3, gfx11 and gfx12 (the gfx9 value
    // makes every gfx11 buffer access out of range). 0x31014000 is CK / CK Tile's gfx10.x word; on gfx11 and gfx12
    // they use 0x31004000. The two differ only in bit 24 (resource bit 120): RESOURCE_LEVEL on gfx10, undocumented
    // on gfx11 (RDNA3 ISA Table 47), Write Compression Enable on gfx12, where Compression Enable (bit 25) is 0 =
    // bypass compression (RDNA4 ISA Table 57). Kept: jitkc's buffer kernels pass on gfx1151 and gfx1201 with it.
    // 0 on gfx1250 (CK, CK Tile and the hip kernel
    // provider's gfx1250 kernels: no legacy format / out-of-range bits; LLVM repacks the gfx1250 resource and
    // maps 0x31014000 to 0 as well, tests/gfx1250/check_gfx1250.py). gfx1250 register file (LLVM 24's model,
    // measured by compiles): up to 1024 VGPRs a wave through s_set_vgpr_msb; LLVM's per-wave budget follows
    // the workgroup size (1024 threads: 128, 256: 512, 64 or fewer: 1024). LDS: 327680 bytes a workgroup
    // (327684 is refused: "local memory exceeds limit (327680)").
    // Register-file facts (from LLVM's occupancy model, clang 23 / TheRock 10.3.0a20261121): vgprFile
    // registers per lane that the waves of a SIMD share (VGPRs, plus AGPRs where unified), vgprGranule the
    // allocation unit, maxWaves per SIMD, agpr "none" / "separate" (its own file of vgprFile) / "unified",
    // sgprFullOccupancy the largest code-object SGPR count (.sgpr_count) that keeps maxWaves. gfx1250 is
    // LLVM's model (no hardware). packedFp32: LLVM's packed-fp32-ops (gfx90a, gfx942, gfx950, gfx9-4-generic,
    // gfx1250; tests/unit/check_target_packed_fp32.py compiles an llvm.fma.v2f32 for every target).
    // name            wave  lds      wmma   mfma   rdna   cdna   gfx  rsrc word3  wmma layout  min LLVM
    {.name="gfx906",          .waveSize=64,  .ldsBytes=65536,   .hasWmma=false, .hasMfma=false, .isRdna=false, .isCdna=false, .gfxMajor=9,  .bufferRsrcWord3=0x00027000, .wmmaLayout="",          .minLlvm=20, .vgprFile=256, .vgprGranule=4, .maxWaves=10, .agpr="none", .sgprFullOccupancy=64}, // GCN5 (Vega 20): no matrix cores
    {.name="gfx908",          .waveSize=64,  .ldsBytes=65536,   .hasWmma=false, .hasMfma=true,  .isRdna=false, .isCdna=true,  .gfxMajor=9,  .bufferRsrcWord3=0x00027000, .wmmaLayout="",          .minLlvm=20, .vgprFile=256, .vgprGranule=4, .maxWaves=10, .agpr="separate", .sgprFullOccupancy=64}, // CDNA1 (MI100)
    {.name="gfx90a",          .waveSize=64,  .ldsBytes=65536,   .hasWmma=false, .hasMfma=true,  .isRdna=false, .isCdna=true,  .gfxMajor=9,  .bufferRsrcWord3=0x00027000, .wmmaLayout="",          .minLlvm=20, .vgprFile=512, .vgprGranule=8, .maxWaves=8, .agpr="unified", .sgprFullOccupancy=80, .packedFp32=true},
    {.name="gfx942",          .waveSize=64,  .ldsBytes=65536,   .hasWmma=false, .hasMfma=true,  .isRdna=false, .isCdna=true,  .gfxMajor=9,  .bufferRsrcWord3=0x00027000, .wmmaLayout="",          .minLlvm=20, .vgprFile=512, .vgprGranule=8, .maxWaves=8, .agpr="unified", .sgprFullOccupancy=80, .packedFp32=true},
    {.name="gfx950",          .waveSize=64,  .ldsBytes=163840,  .hasWmma=false, .hasMfma=true,  .isRdna=false, .isCdna=true,  .gfxMajor=9,  .bufferRsrcWord3=0x00027000, .wmmaLayout="",          .minLlvm=20, .vgprFile=512, .vgprGranule=8, .maxWaves=8, .agpr="unified", .sgprFullOccupancy=80, .packedFp32=true},
    {.name="gfx9-4-generic",  .waveSize=64,  .ldsBytes=65536,   .hasWmma=false, .hasMfma=true,  .isRdna=false, .isCdna=true,  .gfxMajor=9,  .bufferRsrcWord3=0x00027000, .wmmaLayout="",          .minLlvm=20, .vgprFile=512, .vgprGranule=8, .maxWaves=8, .agpr="unified", .sgprFullOccupancy=80, .packedFp32=true}, // gfx942 + gfx950 (LDS of gfx942)
    {.name="gfx1030",         .waveSize=32,  .ldsBytes=65536,   .hasWmma=false, .hasMfma=false, .isRdna=true,  .isCdna=false, .gfxMajor=10, .bufferRsrcWord3=0x31014000, .wmmaLayout="",          .minLlvm=20, .vgprFile=1024, .vgprGranule=16, .maxWaves=16, .agpr="none", .sgprFullOccupancy=106}, // RDNA2: no WMMA
    {.name="gfx1031",         .waveSize=32,  .ldsBytes=65536,   .hasWmma=false, .hasMfma=false, .isRdna=true,  .isCdna=false, .gfxMajor=10, .bufferRsrcWord3=0x31014000, .wmmaLayout="",          .minLlvm=20, .vgprFile=1024, .vgprGranule=16, .maxWaves=16, .agpr="none", .sgprFullOccupancy=106},
    {.name="gfx1032",         .waveSize=32,  .ldsBytes=65536,   .hasWmma=false, .hasMfma=false, .isRdna=true,  .isCdna=false, .gfxMajor=10, .bufferRsrcWord3=0x31014000, .wmmaLayout="",          .minLlvm=20, .vgprFile=1024, .vgprGranule=16, .maxWaves=16, .agpr="none", .sgprFullOccupancy=106},
    {.name="gfx1033",         .waveSize=32,  .ldsBytes=65536,   .hasWmma=false, .hasMfma=false, .isRdna=true,  .isCdna=false, .gfxMajor=10, .bufferRsrcWord3=0x31014000, .wmmaLayout="",          .minLlvm=20, .vgprFile=1024, .vgprGranule=16, .maxWaves=16, .agpr="none", .sgprFullOccupancy=106},
    {.name="gfx1034",         .waveSize=32,  .ldsBytes=65536,   .hasWmma=false, .hasMfma=false, .isRdna=true,  .isCdna=false, .gfxMajor=10, .bufferRsrcWord3=0x31014000, .wmmaLayout="",          .minLlvm=20, .vgprFile=1024, .vgprGranule=16, .maxWaves=16, .agpr="none", .sgprFullOccupancy=106},
    {.name="gfx1035",         .waveSize=32,  .ldsBytes=65536,   .hasWmma=false, .hasMfma=false, .isRdna=true,  .isCdna=false, .gfxMajor=10, .bufferRsrcWord3=0x31014000, .wmmaLayout="",          .minLlvm=20, .vgprFile=1024, .vgprGranule=16, .maxWaves=16, .agpr="none", .sgprFullOccupancy=106},
    {.name="gfx1036",         .waveSize=32,  .ldsBytes=65536,   .hasWmma=false, .hasMfma=false, .isRdna=true,  .isCdna=false, .gfxMajor=10, .bufferRsrcWord3=0x31014000, .wmmaLayout="",          .minLlvm=20, .vgprFile=1024, .vgprGranule=16, .maxWaves=16, .agpr="none", .sgprFullOccupancy=106},
    {.name="gfx1100",         .waveSize=32,  .ldsBytes=65536,   .hasWmma=true,  .hasMfma=false, .isRdna=true,  .isCdna=false, .gfxMajor=11, .bufferRsrcWord3=0x31014000, .wmmaLayout="gfx11",     .minLlvm=20, .vgprFile=1536, .vgprGranule=24, .maxWaves=16, .agpr="none", .sgprFullOccupancy=106},
    {.name="gfx1101",         .waveSize=32,  .ldsBytes=65536,   .hasWmma=true,  .hasMfma=false, .isRdna=true,  .isCdna=false, .gfxMajor=11, .bufferRsrcWord3=0x31014000, .wmmaLayout="gfx11",     .minLlvm=20, .vgprFile=1536, .vgprGranule=24, .maxWaves=16, .agpr="none", .sgprFullOccupancy=106},
    {.name="gfx1102",         .waveSize=32,  .ldsBytes=65536,   .hasWmma=true,  .hasMfma=false, .isRdna=true,  .isCdna=false, .gfxMajor=11, .bufferRsrcWord3=0x31014000, .wmmaLayout="gfx11",     .minLlvm=20, .vgprFile=1024, .vgprGranule=16, .maxWaves=16, .agpr="none", .sgprFullOccupancy=106},
    {.name="gfx1103",         .waveSize=32,  .ldsBytes=65536,   .hasWmma=true,  .hasMfma=false, .isRdna=true,  .isCdna=false, .gfxMajor=11, .bufferRsrcWord3=0x31014000, .wmmaLayout="gfx11",     .minLlvm=20, .vgprFile=1024, .vgprGranule=16, .maxWaves=16, .agpr="none", .sgprFullOccupancy=106},
    {.name="gfx1150",         .waveSize=32,  .ldsBytes=65536,   .hasWmma=true,  .hasMfma=false, .isRdna=true,  .isCdna=false, .gfxMajor=11, .bufferRsrcWord3=0x31014000, .wmmaLayout="gfx11",     .minLlvm=20, .vgprFile=1024, .vgprGranule=16, .maxWaves=16, .agpr="none", .sgprFullOccupancy=106},
    {.name="gfx1151",         .waveSize=32,  .ldsBytes=65536,   .hasWmma=true,  .hasMfma=false, .isRdna=true,  .isCdna=false, .gfxMajor=11, .bufferRsrcWord3=0x31014000, .wmmaLayout="gfx11",     .minLlvm=20, .vgprFile=1536, .vgprGranule=24, .maxWaves=16, .agpr="none", .sgprFullOccupancy=106},
    {.name="gfx1152",         .waveSize=32,  .ldsBytes=65536,   .hasWmma=true,  .hasMfma=false, .isRdna=true,  .isCdna=false, .gfxMajor=11, .bufferRsrcWord3=0x31014000, .wmmaLayout="gfx11",     .minLlvm=20, .vgprFile=1024, .vgprGranule=16, .maxWaves=16, .agpr="none", .sgprFullOccupancy=106},
    {.name="gfx1153",         .waveSize=32,  .ldsBytes=65536,   .hasWmma=true,  .hasMfma=false, .isRdna=true,  .isCdna=false, .gfxMajor=11, .bufferRsrcWord3=0x31014000, .wmmaLayout="gfx11",     .minLlvm=20, .vgprFile=1024, .vgprGranule=16, .maxWaves=16, .agpr="none", .sgprFullOccupancy=106},
    {.name="gfx1200",         .waveSize=32,  .ldsBytes=65536,   .hasWmma=true,  .hasMfma=false, .isRdna=true,  .isCdna=false, .gfxMajor=12, .bufferRsrcWord3=0x31014000, .wmmaLayout="gfx12",     .minLlvm=20, .vgprFile=1536, .vgprGranule=24, .maxWaves=16, .agpr="none", .sgprFullOccupancy=106},
    {.name="gfx1201",         .waveSize=32,  .ldsBytes=65536,   .hasWmma=true,  .hasMfma=false, .isRdna=true,  .isCdna=false, .gfxMajor=12, .bufferRsrcWord3=0x31014000, .wmmaLayout="gfx12",     .minLlvm=20, .vgprFile=1536, .vgprGranule=24, .maxWaves=16, .agpr="none", .sgprFullOccupancy=106},
    {.name="gfx1250",         .waveSize=32,  .ldsBytes=327680,  .hasWmma=true,  .hasMfma=false, .isRdna=false, .isCdna=false, .gfxMajor=12, .bufferRsrcWord3=0x00000000, .wmmaLayout="gfx1250",   .minLlvm=22, .vgprFile=1024, .vgprGranule=16, .maxWaves=16, .agpr="none", .sgprFullOccupancy=106, .packedFp32=true}, // LLVM 20 lacks it
    {.name="gfx11-generic",   .waveSize=32,  .ldsBytes=65536,   .hasWmma=true,  .hasMfma=false, .isRdna=true,  .isCdna=false, .gfxMajor=11, .bufferRsrcWord3=0x31014000, .wmmaLayout="gfx11",     .minLlvm=20, .vgprFile=1024, .vgprGranule=16, .maxWaves=16, .agpr="none", .sgprFullOccupancy=106},
    {.name="gfx12-generic",   .waveSize=32,  .ldsBytes=65536,   .hasWmma=true,  .hasMfma=false, .isRdna=true,  .isCdna=false, .gfxMajor=12, .bufferRsrcWord3=0x31014000, .wmmaLayout="gfx12",     .minLlvm=20, .vgprFile=1536, .vgprGranule=24, .maxWaves=16, .agpr="none", .sgprFullOccupancy=106},
});
// clang-format on

} // namespace

const TargetInfo* findTarget(const std::string& target)
{
    const std::string base = target.substr(0, target.find(':'));
    for(const TargetInfo& t : TARGETS)
    {
        if(base == t.name)
        {
            return &t;
        }
    }
    return nullptr;
}

std::string unknownTargetError(const std::string& target)
{
    std::string known;
    for(const TargetInfo& t : TARGETS)
    {
        known += (known.empty() ? "" : ", ") + std::string(t.name);
    }
    return "unknown target '" + target + "' (known: " + known + ")";
}

std::string parseTargetFeatures(const std::string& target,
                                std::string* processor,
                                std::string* llvmFeatures)
{
    const size_t colon = target.find(':');
    const std::string base = target.substr(0, colon);
    if(processor != nullptr)
    {
        *processor = base;
    }
    if(llvmFeatures != nullptr)
    {
        llvmFeatures->clear();
    }
    if(colon == std::string::npos)
    {
        return {};
    }
    // xnack and sramecc are the only AMDGPU target-id features; of this table only the gfx9 CDNA
    // parts have them. LLVM's canonical order is sramecc before xnack.
    const bool hasIdFeatures = base == "gfx906" || base == "gfx908" || base == "gfx90a"
                               || base == "gfx942" || base == "gfx950" || base == "gfx9-4-generic";
    const std::string rest = target.substr(colon + 1);
    int lastRank = -1;
    size_t pos = 0;
    while(true)
    {
        const size_t next = rest.find(':', pos);
        std::string f
            = rest.substr(pos, next == std::string::npos ? std::string::npos : next - pos);
        int rank = -1;
        if(f == "sramecc+" || f == "sramecc-")
        {
            rank = 0;
        }
        else if(f == "xnack+" || f == "xnack-")
        {
            rank = 1;
        }
        if(rank < 0)
        {
            std::string msg = "target '" + target + "': unknown target feature '";
            msg += f;
            msg += "' (allowed: sramecc+/-, xnack+/-)";
            return msg;
        }
        if(!hasIdFeatures)
        {
            std::string msg = "target '" + target + "': ";
            msg += base;
            msg += " has no '";
            msg += f.substr(0, f.size() - 1);
            msg += "' target feature";
            return msg;
        }
        if(rank <= lastRank)
        {
            return "target '" + target + "': features must appear once each, sramecc before xnack";
        }
        lastRank = rank;
        if(llvmFeatures != nullptr)
        {
            *llvmFeatures += (llvmFeatures->empty() ? "" : ",") + std::string(1, f.back())
                             + f.substr(0, f.size() - 1);
        }
        if(next == std::string::npos)
        {
            break;
        }
        pos = next + 1;
    }
    return {};
}

std::optional<Val> targetFact(const std::string& target, const std::string& name)
{
    const TargetInfo* t = findTarget(target);
    if(t == nullptr)
    {
        return std::nullopt;
    }
    if(name == "name")
    {
        // The processor, without target-id features: "gfx942" for "gfx942:sramecc+:xnack-", as
        // jitkcTargetFactsJson reports it, so a constraint on the name holds for every feature
        // setting of that processor.
        return Val(std::string(t->name));
    }
    if(name == "wave_size")
    {
        return Val(int64_t(t->waveSize));
    }
    if(name == "lds_bytes")
    {
        return Val(t->ldsBytes);
    }
    if(name == "is_rdna")
    {
        return Val(t->isRdna);
    }
    if(name == "is_cdna")
    {
        return Val(t->isCdna);
    }
    if(name == "has_wmma")
    {
        return Val(t->hasWmma);
    }
    if(name == "gfx_major")
    {
        return Val(t->gfxMajor);
    }
    if(name == "has_mfma")
    {
        return Val(t->hasMfma);
    }
    if(name == "buffer_rsrc_word3")
    {
        return Val(t->bufferRsrcWord3);
    }
    if(name == "wmma_layout")
    {
        return Val(std::string(t->wmmaLayout));
    }
    if(name == "vgpr_file")
    {
        return Val(t->vgprFile);
    }
    if(name == "vgpr_granule")
    {
        return Val(t->vgprGranule);
    }
    if(name == "max_waves")
    {
        return Val(t->maxWaves);
    }
    if(name == "agpr")
    {
        return Val(std::string(t->agpr));
    }
    if(name == "sgpr_full_occupancy")
    {
        return Val(t->sgprFullOccupancy);
    }
    if(name == "has_packed_fp32")
    {
        return Val(t->packedFp32);
    }
    return std::nullopt;
}

std::string resolveKnobs(const Descriptor& d,
                         const KnobValues& given,
                         const std::string& target,
                         KnobValues& out)
{
    out.clear();
    if(findTarget(target) == nullptr)
    {
        return unknownTargetError(target);
    }
    if(auto e = parseTargetFeatures(target); !e.empty())
    {
        return e;
    }
    for(const auto& [name, v] : given)
    {
        if(d.knob(name) == nullptr)
        {
            return "unknown knob '" + name + "' (descriptor '" + d.name + "' declares: " + [&] {
                std::string s;
                for(const Knob& k : d.knobs)
                {
                    s += (s.empty() ? "" : ", ") + k.name;
                }
                return s;
            }() + ")";
        }
    }
    for(const Knob& k : d.knobs)
    {
        const auto it = given.find(k.name);
        if(it != given.end())
        {
            out[k.name] = it->second;
        }
        else if(k.def)
        {
            out[k.name] = *k.def;
        }
        else
        {
            return "knob '" + k.name + "' has no value and no default";
        }
        if(auto e = k.checkValue(out[k.name]); !e.empty())
        {
            return e;
        }
    }
    const Expr::Env env = d.withLets([&](const std::string& n) -> std::optional<Val> {
        if(const auto it = out.find(n); it != out.end())
        {
            return it->second;
        }
        if(n.starts_with("target."))
        {
            return targetFact(target, n.substr(7));
        }
        return std::nullopt;
    });
    for(const Expr& c : d.constraints)
    {
        std::string err;
        auto v = c.eval(env, err);
        if(!v)
        {
            return "constraint '" + c.text() + "': " + err;
        }
        if(!std::holds_alternative<bool>(*v))
        {
            return "constraint '" + c.text() + "' is not boolean";
        }
        if(!std::get<bool>(*v))
        {
            return "constraint violated: " + c.text() + "  (knobs: " + knobsJson(out) + ", target "
                   + target + ")";
        }
    }
    return {};
}

std::string expandTemplate(const std::string& tmpl, const KnobValues& knobs, std::string& err)
{
    std::string out;
    size_t pos = 0;
    while(pos < tmpl.size())
    {
        const size_t s = tmpl.find("${", pos);
        if(s == std::string::npos)
        {
            out += tmpl.substr(pos);
            break;
        }
        const size_t e = tmpl.find('}', s);
        if(e == std::string::npos)
        {
            err = "unterminated ${ in '" + tmpl + "'";
            return {};
        }
        out += tmpl.substr(pos, s - pos);
        const std::string name = tmpl.substr(s + 2, e - s - 2);
        const auto it = knobs.find(name);
        if(it == knobs.end())
        {
            err = "type '" + tmpl + "' references unknown knob '";
            err += name;
            err += '\'';
            return {};
        }
        if(auto* str = std::get_if<std::string>(&it->second))
        {
            out += *str;
        }
        else
        {
            out += valStr(it->second);
        }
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
        {
            j[n] = *i;
        }
        else if(auto* b = std::get_if<bool>(&v))
        {
            j[n] = *b;
        }
        else
        {
            j[n] = std::get<std::string>(v);
        }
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
        {
            continue;
        }
        const size_t colon = t.find(':');
        if(colon == std::string::npos)
        {
            return "kernel file line " + std::to_string(lineNo)
                   + ": expected 'key: value' or 'code:'";
        }
        const std::string key = t.substr(0, colon);
        std::string val = t.substr(colon + 1);
        val.erase(0, val.find_first_not_of(" \t"));
        while(!val.empty() && (val.back() == ' ' || val.back() == '\r'))
        {
            val.pop_back();
        }
        if(key == "code")
        {
            inCode = true;
            out.codeFirstLine = lineNo + 1;
            if(!val.empty() && val != "|")
            {
                return "kernel file line " + std::to_string(lineNo)
                       + ": put code on the lines after 'code:'";
            }
            continue;
        }
        out.header[key] = val;
    }
    if(!inCode)
    {
        return "kernel file has no 'code:' section";
    }
    // Remove the common indentation so the code block can be indented under 'code:'.
    size_t indent = std::string::npos;
    for(const std::string& l : codeLines)
    {
        const size_t p = l.find_first_not_of(" \t");
        if(p != std::string::npos)
        {
            indent = std::min(indent, p);
        }
    }
    if(indent == std::string::npos)
    {
        indent = 0;
    }
    for(const std::string& l : codeLines)
    {
        out.code += (l.size() > indent ? l.substr(indent) : std::string()) + "\n";
    }
    return {};
}

} // namespace jitkc::desc
