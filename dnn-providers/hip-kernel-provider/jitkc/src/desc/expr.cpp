// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "desc/expr.h"

#include "core/portable_math.h"

#include <cctype>
#include <cstdint>

namespace jitkc::desc
{

std::string valStr(const Val& v)
{
    if(auto* i = std::get_if<int64_t>(&v))
        return std::to_string(*i);
    if(auto* b = std::get_if<bool>(&v))
        return *b ? "true" : "false";
    return "\"" + std::get<std::string>(v) + "\"";
}

struct Node
{
    enum class K
    {
        Lit,
        Name,
        Unary,
        Binary,
        Ternary,
        Call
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
        : s_(s)
    {
    }

    std::shared_ptr<Node> parseAll(std::string& err)
    {
        auto n = ternary();
        skip();
        if(err_.empty() && pos_ != s_.size())
            err_ = "unexpected '" + s_.substr(pos_, 1) + "' at offset " + std::to_string(pos_);
        err = err_;
        return err_.empty() ? n : nullptr;
    }

private:
    void skip()
    {
        while(pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_])))
            ++pos_;
    }
    bool eat(const char* tok)
    {
        skip();
        size_t n = std::char_traits<char>::length(tok);
        if(s_.compare(pos_, n, tok) == 0)
        {
            pos_ += n;
            return true;
        }
        return false;
    }
    std::shared_ptr<Node> mk(Node::K k, std::string name, std::vector<std::shared_ptr<Node>> kids)
    {
        // Size limit: a left-deep chain ("1 + 1 + ... + 1") is as deep as it is long, and the
        // evaluator and destructor recurse over it.
        if(++nodes_ == kMaxNodes)
            fail("expression longer than " + std::to_string(kMaxNodes) + " terms");
        auto n = std::make_shared<Node>();
        n->k = k;
        n->name = std::move(name);
        n->kids = std::move(kids);
        return n;
    }
    // Nesting limit: the parser and evaluator recurse, so "((((...1...))))" or "!!!!...true" from
    // a damaged descriptor must stop with a diagnostic, not overflow the host's stack.
    static constexpr int kMaxDepth = 200;
    static constexpr int kMaxNodes = 1000;
    struct Depth
    {
        Parser& p;
        explicit Depth(Parser& pp)
            : p(pp)
        {
            if(++p.depth_ > kMaxDepth)
                p.fail("expression nested deeper than " + std::to_string(kMaxDepth) + " levels");
        }
        ~Depth()
        {
            --p.depth_;
        }
    };
    bool tooDeep() const
    {
        return depth_ > kMaxDepth;
    }

    std::shared_ptr<Node> ternary()
    {
        Depth d(*this);
        if(tooDeep())
        {
            pos_ = s_.size();
            return mk(Node::K::Lit, "", {});
        }
        auto c = binary(0);
        if(eat("?"))
        {
            auto a = ternary();
            if(!eat(":"))
            {
                fail("expected ':' in ?: expression");
                return c;
            }
            auto b = ternary();
            return mk(Node::K::Ternary, "?:", {c, a, b});
        }
        return c;
    }
    // Precedence climbing over the binary operator table.
    std::shared_ptr<Node> binary(int level)
    {
        static const std::vector<std::vector<const char*>> levels
            = {{"||"}, {"&&"}, {"==", "!="}, {"<=", ">=", "<", ">"}, {"+", "-"}, {"*", "/", "%"}};
        if(level == static_cast<int>(levels.size()))
            return unary();
        auto lhs = binary(level + 1);
        while(err_.empty())
        {
            const char* hit = nullptr;
            for(const char* op : levels[level])
                if(eat(op))
                {
                    hit = op;
                    break;
                }
            if(!hit)
                return lhs;
            auto rhs = binary(level + 1);
            lhs = mk(Node::K::Binary, hit, {lhs, rhs});
        }
        return lhs;
    }
    std::shared_ptr<Node> unary()
    {
        Depth d(*this);
        if(tooDeep())
        {
            pos_ = s_.size();
            return mk(Node::K::Lit, "", {});
        }
        if(eat("!"))
            return mk(Node::K::Unary, "!", {unary()});
        if(eat("-"))
            return mk(Node::K::Unary, "-", {unary()});
        return primary();
    }
    std::shared_ptr<Node> primary()
    {
        skip();
        if(pos_ >= s_.size())
        {
            fail("unexpected end of expression");
            return mk(Node::K::Lit, "", {});
        }
        char c = s_[pos_];
        if(c == '(')
        {
            ++pos_;
            auto n = ternary();
            if(!eat(")"))
                fail("expected ')'");
            return n;
        }
        if(c == '"')
        {
            size_t end = s_.find('"', pos_ + 1);
            if(end == std::string::npos)
            {
                fail("unterminated string");
                return mk(Node::K::Lit, "", {});
            }
            auto n = mk(Node::K::Lit, "", {});
            n->lit = s_.substr(pos_ + 1, end - pos_ - 1);
            pos_ = end + 1;
            return n;
        }
        if(std::isdigit(static_cast<unsigned char>(c)))
        {
            size_t end = pos_;
            while(end < s_.size() && std::isalnum(static_cast<unsigned char>(s_[end])))
                ++end;
            auto n = mk(Node::K::Lit, "", {});
            try
            {
                n->lit = static_cast<int64_t>(std::stoll(s_.substr(pos_, end - pos_), nullptr, 0));
            }
            catch(...)
            {
                fail("bad integer literal '" + s_.substr(pos_, end - pos_) + "'");
            }
            pos_ = end;
            return n;
        }
        if(std::isalpha(static_cast<unsigned char>(c)) || c == '_')
        {
            size_t end = pos_;
            while(end < s_.size()
                  && (std::isalnum(static_cast<unsigned char>(s_[end])) || s_[end] == '_'
                      || s_[end] == '.'))
                ++end;
            std::string id = s_.substr(pos_, end - pos_);
            pos_ = end;
            if(id == "true" || id == "false")
            {
                auto n = mk(Node::K::Lit, "", {});
                n->lit = (id == "true");
                return n;
            }
            if(eat("("))
            {
                std::vector<std::shared_ptr<Node>> args;
                if(!eat(")"))
                {
                    do
                        args.push_back(ternary());
                    while(err_.empty() && eat(","));
                    if(!eat(")"))
                        fail("expected ')' after arguments to " + id);
                }
                return mk(Node::K::Call, id, args);
            }
            return mk(Node::K::Name, id, {});
        }
        fail(std::string("unexpected '") + c + "'");
        ++pos_;
        return mk(Node::K::Lit, "", {});
    }
    void fail(const std::string& m)
    {
        if(err_.empty())
            err_ = m;
    }

    const std::string& s_;
    size_t pos_ = 0;
    int depth_ = 0;
    int nodes_ = 0;
    std::string err_;
};

struct Evaluator
{
    const Expr::Env& env;
    std::string& err;

    std::optional<Val> fail(const std::string& m)
    {
        if(err.empty())
            err = m;
        return std::nullopt;
    }
    std::optional<int64_t> asInt(const Node& n)
    {
        auto v = eval(n);
        if(!v)
            return std::nullopt;
        if(auto* i = std::get_if<int64_t>(&*v))
            return *i;
        fail("expected an integer, got " + valStr(*v));
        return std::nullopt;
    }
    std::optional<bool> asBool(const Node& n)
    {
        auto v = eval(n);
        if(!v)
            return std::nullopt;
        if(auto* b = std::get_if<bool>(&*v))
            return *b;
        fail("expected a boolean, got " + valStr(*v));
        return std::nullopt;
    }

    std::optional<Val> eval(const Node& n)
    {
        // Ternary chains ("1 ? 1 ? ... : 1 : 1") nest without parentheses; the parser bounds their depth too.
        switch(n.k)
        {
        case Node::K::Lit:
            return n.lit;
        case Node::K::Name:
        {
            auto v = env(n.name);
            if(!v)
                return fail("unknown name '" + n.name + "'");
            return v;
        }
        case Node::K::Unary:
            if(n.name == "!")
            {
                auto b = asBool(*n.kids[0]);
                return b ? std::optional<Val>(!*b) : std::nullopt;
            }
            else
            {
                auto i = asInt(*n.kids[0]);
                if(i && *i == INT64_MIN)
                    return fail("integer overflow in '-'");
                return i ? std::optional<Val>(-*i) : std::nullopt;
            }
        case Node::K::Ternary:
        {
            auto c = asBool(*n.kids[0]);
            if(!c)
                return std::nullopt;
            return eval(*n.kids[*c ? 1 : 2]);
        }
        case Node::K::Binary:
        {
            const std::string& op = n.name;
            if(op == "&&" || op == "||")
            {
                auto a = asBool(*n.kids[0]);
                if(!a)
                    return std::nullopt;
                if(op == "&&" && !*a)
                    return Val(false);
                if(op == "||" && *a)
                    return Val(true);
                auto b = asBool(*n.kids[1]);
                return b ? std::optional<Val>(*b) : std::nullopt;
            }
            if(op == "==" || op == "!=")
            {
                auto a = eval(*n.kids[0]);
                auto b = eval(*n.kids[1]);
                if(!a || !b)
                    return std::nullopt;
                if(a->index() != b->index())
                    return fail("cannot compare " + valStr(*a) + " with " + valStr(*b));
                return Val((*a == *b) == (op == "=="));
            }
            auto a = asInt(*n.kids[0]);
            auto b = asInt(*n.kids[1]);
            if(!a || !b)
                return std::nullopt;
            if(op == "<")
                return Val(*a < *b);
            if(op == "<=")
                return Val(*a <= *b);
            if(op == ">")
                return Val(*a > *b);
            if(op == ">=")
                return Val(*a >= *b);
            // 64-bit arithmetic is checked: overflow is a diagnostic, never UB or SIGFPE.
            int64_t r = 0;
            if(op == "+" || op == "-" || op == "*")
            {
                bool ovf = op == "+"   ? jitkc::addOverflow(*a, *b, &r)
                           : op == "-" ? jitkc::subOverflow(*a, *b, &r)
                                       : jitkc::mulOverflow(*a, *b, &r);
                if(ovf)
                    return fail("integer overflow in '" + op + "'");
                return Val(r);
            }
            if(*b == 0)
                return fail("division by zero in '" + op + "'");
            if(*a == INT64_MIN && *b == -1)
                return fail("integer overflow in '" + op + "'");
            if(op == "/")
                return Val(*a / *b);
            return Val(*a % *b);
        }
        case Node::K::Call:
        {
            std::vector<int64_t> args;
            for(auto& k : n.kids)
            {
                auto i = asInt(*k);
                if(!i)
                    return std::nullopt;
                args.push_back(*i);
            }
            auto need = [&](size_t c) {
                if(args.size() != c)
                    fail(n.name + " takes " + std::to_string(c) + " arguments");
                return args.size() == c;
            };
            if(n.name == "ceil_div")
            {
                if(!need(2))
                    return std::nullopt;
                if(args[1] <= 0)
                    return fail("ceil_div by a non-positive divisor");
                int64_t t;
                if(jitkc::addOverflow(args[0], args[1] - 1, &t))
                    return fail("integer overflow in ceil_div");
                return Val(t / args[1]);
            }
            if(n.name == "align_up")
            {
                if(!need(2))
                    return std::nullopt;
                if(args[1] <= 0)
                    return fail("align_up to a non-positive alignment");
                int64_t t;
                if(jitkc::addOverflow(args[0], args[1] - 1, &t)
                   || jitkc::mulOverflow(t / args[1], args[1], &t))
                    return fail("integer overflow in align_up");
                return Val(t);
            }
            if(n.name == "min" || n.name == "max")
            {
                if(args.empty())
                    return fail(n.name + " needs arguments");
                int64_t r = args[0];
                for(int64_t x : args)
                    r = n.name == "min" ? std::min(r, x) : std::max(r, x);
                return Val(r);
            }
            if(n.name == "is_pow2")
            {
                if(!need(1))
                    return std::nullopt;
                return Val(args[0] > 0 && (args[0] & (args[0] - 1)) == 0);
            }
            if(n.name == "log2")
            {
                if(!need(1))
                    return std::nullopt;
                if(args[0] <= 0)
                    return fail("log2 of non-positive value");
                int64_t r = 0;
                for(uint64_t x = static_cast<uint64_t>(args[0]); x > 1; x >>= 1)
                    ++r;
                return Val(r);
            }
            return fail("unknown function '" + n.name + "'");
        }
        }
        return fail("bad expression node");
    }
};

void collect(const Node& n, std::vector<std::string>& out)
{
    if(n.k == Node::K::Name)
        out.push_back(n.name);
    for(auto& k : n.kids)
        collect(*k, out);
}

} // namespace

std::optional<Expr> Expr::parse(const std::string& text, std::string& err)
{
    Parser p(text);
    auto root = p.parseAll(err);
    if(!root)
        return std::nullopt;
    Expr e;
    e.text_ = text;
    e.root_ = root;
    return e;
}

std::optional<Val> Expr::eval(const Env& env, std::string& err) const
{
    Evaluator ev{env, err};
    return ev.eval(*root_);
}

std::vector<std::string> Expr::names() const
{
    std::vector<std::string> out;
    collect(*root_, out);
    return out;
}

} // namespace jitkc::desc
