// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "desc/expr.h"

#include "core/portable_math.h"

#include <bit>
#include <cctype>
#include <cstdint>
#include <utility>

namespace jitkc::desc
{

std::string valStr(const Val& v)
{
    if(auto* i = std::get_if<int64_t>(&v))
    {
        return std::to_string(*i);
    }
    if(auto* b = std::get_if<bool>(&v))
    {
        return *b ? "true" : "false";
    }
    return "\"" + std::get<std::string>(v) + "\"";
}

struct Node
{
    enum class K
    {
        LIT,
        NAME,
        UNARY,
        BINARY,
        TERNARY,
        CALL
    } k;
    Val lit;
    std::string name; // identifier, operator or function name
    std::vector<std::shared_ptr<Node>> kids;
};

namespace
{

class Parser
{
public:
    explicit Parser(const std::string& s)
        : _s(s)
    {
    }

    std::shared_ptr<Node> parseAll(std::string& err)
    {
        const auto n = ternary();
        skip();
        if(_err.empty() && _pos != _s.size())
        {
            _err = "unexpected '" + _s.substr(_pos, 1) + "' at offset " + std::to_string(_pos);
        }
        err = _err;
        return _err.empty() ? n : nullptr;
    }

private:
    void skip()
    {
        while(_pos < _s.size() && (std::isspace(static_cast<unsigned char>(_s[_pos])) != 0))
        {
            ++_pos;
        }
    }
    bool eat(const char* tok)
    {
        skip();
        const size_t n = std::char_traits<char>::length(tok);
        if(_s.compare(_pos, n, tok) == 0)
        {
            _pos += n;
            return true;
        }
        return false;
    }
    std::shared_ptr<Node> mk(Node::K k, std::string name, std::vector<std::shared_ptr<Node>> kids)
    {
        // Size limit: a left-deep chain ("1 + 1 + ... + 1") is as deep as it is long, and the
        // evaluator and destructor recurse over it.
        if(++_nodes == MAX_NODES)
        {
            fail("expression longer than " + std::to_string(MAX_NODES) + " terms");
        }
        auto n = std::make_shared<Node>();
        n->k = k;
        n->name = std::move(name);
        n->kids = std::move(kids);
        return n;
    }
    // Nesting limit: the parser and evaluator recurse, so "((((...1...))))" or "!!!!...true" from
    // a damaged descriptor must stop with a diagnostic, not overflow the host's stack.
    static constexpr int MAX_DEPTH = 200;
    static constexpr int MAX_NODES = 1000;
    struct Depth
    {
        Parser& p;
        explicit Depth(Parser& pp)
            : p(pp)
        {
            if(++p._depth > MAX_DEPTH)
            {
                p.fail("expression nested deeper than " + std::to_string(MAX_DEPTH) + " levels");
            }
        }
        ~Depth()
        {
            --p._depth;
        }
    };
    bool tooDeep() const
    {
        return _depth > MAX_DEPTH;
    }

    std::shared_ptr<Node> ternary()
    {
        const Depth d(*this);
        if(tooDeep())
        {
            _pos = _s.size();
            return mk(Node::K::LIT, "", {});
        }
        auto c = binary(0);
        if(eat("?"))
        {
            const auto a = ternary();
            if(!eat(":"))
            {
                fail("expected ':' in ?: expression");
                return c;
            }
            const auto b = ternary();
            return mk(Node::K::TERNARY, "?:", {c, a, b});
        }
        return c;
    }
    // Precedence climbing over the binary operator table.
    std::shared_ptr<Node> binary(int level)
    {
        static const std::vector<std::vector<const char*>> s_levels
            = {{"||"}, {"&&"}, {"==", "!="}, {"<=", ">=", "<", ">"}, {"+", "-"}, {"*", "/", "%"}};
        if(std::cmp_equal(level, s_levels.size()))
        {
            return unary();
        }
        auto lhs = binary(level + 1);
        while(_err.empty())
        {
            const char* hit = nullptr;
            for(const char* op : s_levels[level])
            {
                if(eat(op))
                {
                    hit = op;
                    break;
                }
            }
            if(hit == nullptr)
            {
                return lhs;
            }
            const auto rhs = binary(level + 1);
            lhs = mk(Node::K::BINARY, hit, {lhs, rhs});
        }
        return lhs;
    }
    std::shared_ptr<Node> unary()
    {
        const Depth d(*this);
        if(tooDeep())
        {
            _pos = _s.size();
            return mk(Node::K::LIT, "", {});
        }
        if(eat("!"))
        {
            return mk(Node::K::UNARY, "!", {unary()});
        }
        if(eat("-"))
        {
            return mk(Node::K::UNARY, "-", {unary()});
        }
        return primary();
    }
    std::shared_ptr<Node> primary()
    {
        skip();
        if(_pos >= _s.size())
        {
            fail("unexpected end of expression");
            return mk(Node::K::LIT, "", {});
        }
        const char c = _s[_pos];
        if(c == '(')
        {
            ++_pos;
            auto n = ternary();
            if(!eat(")"))
            {
                fail("expected ')'");
            }
            return n;
        }
        if(c == '"')
        {
            const size_t end = _s.find('"', _pos + 1);
            if(end == std::string::npos)
            {
                fail("unterminated string");
                return mk(Node::K::LIT, "", {});
            }
            auto n = mk(Node::K::LIT, "", {});
            n->lit = _s.substr(_pos + 1, end - _pos - 1);
            _pos = end + 1;
            return n;
        }
        if(std::isdigit(static_cast<unsigned char>(c)) != 0)
        {
            size_t end = _pos;
            while(end < _s.size() && (std::isalnum(static_cast<unsigned char>(_s[end])) != 0))
            {
                ++end;
            }
            auto n = mk(Node::K::LIT, "", {});
            try
            {
                n->lit = static_cast<int64_t>(std::stoll(_s.substr(_pos, end - _pos), nullptr, 0));
            }
            catch(...)
            {
                fail("bad integer literal '" + _s.substr(_pos, end - _pos) + "'");
            }
            _pos = end;
            return n;
        }
        if((std::isalpha(static_cast<unsigned char>(c)) != 0) || c == '_')
        {
            size_t end = _pos;
            while(end < _s.size()
                  && ((std::isalnum(static_cast<unsigned char>(_s[end])) != 0) || _s[end] == '_'
                      || _s[end] == '.'))
            {
                ++end;
            }
            const std::string id = _s.substr(_pos, end - _pos);
            _pos = end;
            if(id == "true" || id == "false")
            {
                auto n = mk(Node::K::LIT, "", {});
                n->lit = (id == "true");
                return n;
            }
            if(eat("("))
            {
                std::vector<std::shared_ptr<Node>> args;
                if(!eat(")"))
                {
                    do
                    {
                        args.push_back(ternary());
                    } while(_err.empty() && eat(","));
                    if(!eat(")"))
                    {
                        fail("expected ')' after arguments to " + id);
                    }
                }
                return mk(Node::K::CALL, id, args);
            }
            return mk(Node::K::NAME, id, {});
        }
        fail(std::string("unexpected '") + c + "'");
        ++_pos;
        return mk(Node::K::LIT, "", {});
    }
    void fail(const std::string& m)
    {
        if(_err.empty())
        {
            _err = m;
        }
    }

    const std::string& _s;
    size_t _pos = 0;
    int _depth = 0;
    int _nodes = 0;
    std::string _err;
};

struct Evaluator
{
    const Expr::Env& env;
    std::string& err;

    std::optional<Val> fail(const std::string& m)
    {
        if(err.empty())
        {
            err = m;
        }
        return std::nullopt;
    }
    std::optional<int64_t> asInt(const Node& n)
    {
        auto v = eval(n);
        if(!v)
        {
            return std::nullopt;
        }
        if(auto* i = std::get_if<int64_t>(&*v))
        {
            return *i;
        }
        fail("expected an integer, got " + valStr(*v));
        return std::nullopt;
    }
    std::optional<bool> asBool(const Node& n)
    {
        auto v = eval(n);
        if(!v)
        {
            return std::nullopt;
        }
        if(auto* b = std::get_if<bool>(&*v))
        {
            return *b;
        }
        fail("expected a boolean, got " + valStr(*v));
        return std::nullopt;
    }

    std::optional<Val> eval(const Node& n)
    {
        // Ternary chains ("1 ? 1 ? ... : 1 : 1") nest without parentheses; the parser bounds their depth too.
        switch(n.k)
        {
        case Node::K::LIT:
            return n.lit;
        case Node::K::NAME:
        {
            auto v = env(n.name);
            if(!v)
            {
                return fail("unknown name '" + n.name + "'");
            }
            return v;
        }
        case Node::K::UNARY:
        {
            if(n.name == "!")
            {
                auto b = asBool(*n.kids[0]);
                return b ? std::optional<Val>(!*b) : std::nullopt;
            }
            auto i = asInt(*n.kids[0]);
            if(i && *i == INT64_MIN)
            {
                return fail("integer overflow in '-'");
            }
            return i ? std::optional<Val>(-*i) : std::nullopt;
        }
        case Node::K::TERNARY:
        {
            auto c = asBool(*n.kids[0]);
            if(!c)
            {
                return std::nullopt;
            }
            return eval(*n.kids[*c ? 1 : 2]);
        }
        case Node::K::BINARY:
        {
            const std::string& op = n.name;
            if(op == "&&" || op == "||")
            {
                auto a = asBool(*n.kids[0]);
                if(!a)
                {
                    return std::nullopt;
                }
                if(op == "&&" && !*a)
                {
                    return Val(false);
                }
                if(op == "||" && *a)
                {
                    return Val(true);
                }
                auto b = asBool(*n.kids[1]);
                return b ? std::optional<Val>(*b) : std::nullopt;
            }
            if(op == "==" || op == "!=")
            {
                auto a = eval(*n.kids[0]);
                auto b = eval(*n.kids[1]);
                if(!a || !b)
                {
                    return std::nullopt;
                }
                if(a->index() != b->index())
                {
                    return fail("cannot compare " + valStr(*a) + " with " + valStr(*b));
                }
                return Val((*a == *b) == (op == "=="));
            }
            auto a = asInt(*n.kids[0]);
            auto b = asInt(*n.kids[1]);
            if(!a || !b)
            {
                return std::nullopt;
            }
            if(op == "<")
            {
                return Val(*a < *b);
            }
            if(op == "<=")
            {
                return Val(*a <= *b);
            }
            if(op == ">")
            {
                return Val(*a > *b);
            }
            if(op == ">=")
            {
                return Val(*a >= *b);
            }
            // 64-bit arithmetic is checked: overflow is a diagnostic, never UB or SIGFPE.
            int64_t r = 0;
            if(op == "+" || op == "-" || op == "*")
            {
                bool ovf = false;
                if(op == "+")
                {
                    ovf = jitkc::addOverflow(*a, *b, &r);
                }
                else if(op == "-")
                {
                    ovf = jitkc::subOverflow(*a, *b, &r);
                }
                else
                {
                    ovf = jitkc::mulOverflow(*a, *b, &r);
                }
                if(ovf)
                {
                    return fail("integer overflow in '" + op + "'");
                }
                return Val(r);
            }
            if(*b == 0)
            {
                return fail("division by zero in '" + op + "'");
            }
            if(*a == INT64_MIN && *b == -1)
            {
                return fail("integer overflow in '" + op + "'");
            }
            if(op == "/")
            {
                return Val(*a / *b);
            }
            return Val(*a % *b);
        }
        case Node::K::CALL:
        {
            std::vector<int64_t> args;
            for(auto& k : n.kids)
            {
                auto i = asInt(*k);
                if(!i)
                {
                    return std::nullopt;
                }
                args.push_back(*i);
            }
            const auto need = [&](size_t c) {
                if(args.size() != c)
                {
                    fail(n.name + " takes " + std::to_string(c) + " arguments");
                }
                return args.size() == c;
            };
            if(n.name == "ceil_div")
            {
                if(!need(2))
                {
                    return std::nullopt;
                }
                if(args[1] <= 0)
                {
                    return fail("ceil_div by a non-positive divisor");
                }
                int64_t t;
                if(jitkc::addOverflow(args[0], args[1] - 1, &t))
                {
                    return fail("integer overflow in ceil_div");
                }
                return Val(t / args[1]);
            }
            if(n.name == "align_up")
            {
                if(!need(2))
                {
                    return std::nullopt;
                }
                if(args[1] <= 0)
                {
                    return fail("align_up to a non-positive alignment");
                }
                int64_t t;
                if(jitkc::addOverflow(args[0], args[1] - 1, &t)
                   || jitkc::mulOverflow(t / args[1], args[1], &t))
                {
                    return fail("integer overflow in align_up");
                }
                return Val(t);
            }
            if(n.name == "min" || n.name == "max")
            {
                if(args.empty())
                {
                    return fail(n.name + " needs arguments");
                }
                int64_t r = args[0];
                for(const int64_t x : args)
                {
                    r = n.name == "min" ? std::min(r, x) : std::max(r, x);
                }
                return Val(r);
            }
            if(n.name == "is_pow2")
            {
                if(!need(1))
                {
                    return std::nullopt;
                }
                return Val(args[0] > 0 && (args[0] & (args[0] - 1)) == 0);
            }
            // Magic-number division (std.index.divisor_from / divisor64_from): l = ceil(log2 d) and
            // m = floor(2^N (2^l - d) / d) + 1, biased by -2^(N-1) so it fits a signed value.
            if(n.name == "udiv_shift" || n.name == "udiv_magic32" || n.name == "udiv_magic64")
            {
                if(!need(1))
                {
                    return std::nullopt;
                }
                const int64_t d = args[0];
                const bool wide = n.name == "udiv_magic64";
                if(d < 1 || d >= (int64_t{1} << (wide || n.name == "udiv_shift" ? 32 : 31)))
                {
                    return fail(n.name + " of " + std::to_string(d) + " (1 <= d < 2^"
                                + (wide || n.name == "udiv_shift" ? "32" : "31") + ")");
                }
                const int l = d == 1 ? 0 : 64 - std::countl_zero(static_cast<uint64_t>(d - 1));
                if(n.name == "udiv_shift")
                {
                    return Val(int64_t{l});
                }
                // 64-by-32 long division in two 32-bit steps (2^l - d < d < 2^32): no 128-bit type
                const auto ud = static_cast<uint64_t>(d);
                const uint64_t a = (uint64_t{1} << l) - ud;
                const uint64_t qh = (a << 32) / ud;
                if(!wide)
                {
                    // m = qh + 1 < 2^32; m - 2^31 (mod 2^32) flips m's top bit
                    return Val(
                        int64_t{static_cast<int32_t>(static_cast<uint32_t>(qh + 1) ^ 0x80000000U)});
                }
                const uint64_t ql = (((a << 32) % ud) << 32) / ud;
                // m = qh * 2^32 + ql + 1 (mod 2^64); m - 2^63 (mod 2^64) flips m's top bit
                return Val(static_cast<int64_t>(((qh << 32) + ql + 1) ^ (uint64_t{1} << 63)));
            }
            if(n.name == "pow2")
            {
                if(!need(1))
                {
                    return std::nullopt;
                }
                if(args[0] < 0 || args[0] > 62)
                {
                    return fail("pow2 of " + std::to_string(args[0]) + " (0 <= n <= 62)");
                }
                return Val(int64_t{1} << args[0]);
            }
            if(n.name == "log2")
            {
                if(!need(1))
                {
                    return std::nullopt;
                }
                if(args[0] <= 0)
                {
                    return fail("log2 of non-positive value");
                }
                int64_t r = 0;
                for(auto x = static_cast<uint64_t>(args[0]); x > 1; x >>= 1)
                {
                    ++r;
                }
                return Val(r);
            }
            return fail("unknown function '" + n.name + "'");
        }
        }
        return fail("bad expression node");
    }
};

// Partial evaluation for Expr::mayHold: a value is known, an error, or unknown (it depends on a name not bound
// yet); a boolean is the set of outcomes still possible (true, false, error).
struct Partial
{
    enum : uint8_t
    {
        T = 1,
        F = 2,
        E = 4,
        ALL = 7
    };
    bool unknown = false;
    bool error = false;
    Val v;
};

struct PartialEvaluator
{
    const Expr::Env& env;
    const std::function<bool(const std::string&)>& unknown;

    static Partial known(Val v)
    {
        Partial p;
        p.v = std::move(v);
        return p;
    }
    static Partial err()
    {
        Partial p;
        p.error = true;
        return p;
    }
    static Partial unk()
    {
        Partial p;
        p.unknown = true;
        return p;
    }

    // The outcomes of n as a condition (a known non-boolean is an error, as Evaluator::asBool).
    uint8_t outcomes(const Node& n)
    {
        if(n.k == Node::K::UNARY && n.name == "!")
        {
            const uint8_t a = outcomes(*n.kids[0]);
            return static_cast<uint8_t>(((a & Partial::T) != 0 ? Partial::F : 0)
                                        | ((a & Partial::F) != 0 ? Partial::T : 0)
                                        | (a & Partial::E));
        }
        if(n.k == Node::K::BINARY && (n.name == "&&" || n.name == "||"))
        {
            const uint8_t a = outcomes(*n.kids[0]);
            const bool needB = n.name == "&&" ? (a & Partial::T) != 0 : (a & Partial::F) != 0;
            const uint8_t b = needB ? outcomes(*n.kids[1]) : 0;
            uint8_t r = a & Partial::E;
            if(n.name == "&&")
            {
                r |= (a & Partial::F) | b;
            }
            else
            {
                r |= (a & Partial::T) | b;
            }
            return r;
        }
        if(n.k == Node::K::TERNARY)
        {
            const uint8_t c = outcomes(*n.kids[0]);
            uint8_t r = c & Partial::E;
            if((c & Partial::T) != 0)
            {
                r |= outcomes(*n.kids[1]);
            }
            if((c & Partial::F) != 0)
            {
                r |= outcomes(*n.kids[2]);
            }
            return r;
        }
        const Partial p = value(n);
        if(p.unknown)
        {
            return Partial::ALL;
        }
        if(p.error || !std::holds_alternative<bool>(p.v))
        {
            return Partial::E;
        }
        return std::get<bool>(p.v) ? Partial::T : Partial::F;
    }

    // The value of n: known only when every name it reads is known (else unknown); errors as the evaluator.
    Partial value(const Node& n)
    {
        switch(n.k)
        {
        case Node::K::LIT:
            return known(n.lit);
        case Node::K::NAME:
        {
            if(unknown(n.name))
            {
                return unk();
            }
            auto v = env(n.name);
            return v ? known(*v) : err();
        }
        default:
            break;
        }
        // Anything else: unknown if a name below is unknown, else the exact evaluation.
        if(readsUnknown(n))
        {
            return unk();
        }
        std::string e;
        Evaluator ev{.env = env, .err = e};
        auto v = ev.eval(n);
        return v ? known(*v) : err();
    }

    bool readsUnknown(const Node& n)
    {
        if(n.k == Node::K::NAME)
        {
            return unknown(n.name);
        }
        for(const auto& k : n.kids)
        {
            if(readsUnknown(*k))
            {
                return true;
            }
        }
        return false;
    }
};

void collect(const Node& n, std::vector<std::string>& out)
{
    if(n.k == Node::K::NAME)
    {
        out.push_back(n.name);
    }
    for(auto& k : n.kids)
    {
        collect(*k, out);
    }
}

} // namespace

std::optional<Expr> Expr::parse(const std::string& text, std::string& err)
{
    Parser p(text);
    const auto root = p.parseAll(err);
    if(!root)
    {
        return std::nullopt;
    }
    Expr e;
    e._text = text;
    e._root = root;
    auto names = std::make_shared<std::vector<std::string>>();
    collect(*root, *names);
    e._names = std::move(names);
    return e;
}

std::optional<Val> Expr::eval(const Env& env, std::string& err) const
{
    Evaluator ev{.env = env, .err = err};
    return ev.eval(*_root);
}

bool Expr::mayHold(const Env& env, const std::function<bool(const std::string&)>& unknown) const
{
    PartialEvaluator pe{.env = env, .unknown = unknown};
    return (pe.outcomes(*_root) & Partial::T) != 0;
}

const std::vector<std::string>& Expr::names() const
{
    static const std::vector<std::string> s_none;
    return _names ? *_names : s_none;
}

} // namespace jitkc::desc
