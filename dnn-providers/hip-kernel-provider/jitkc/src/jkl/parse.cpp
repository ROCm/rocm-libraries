// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jkl parser. The grammar is Lua 5.4's (reference manual, section 9) minus goto, labels and local attributes.
//
// Source lines. IR ops and diagnostics name the line an operation runs at, so the parser records, for each
// operation, the line the reference implementation attributes to it:
//  - a call: the line of its argument list's first token ('(', '{' or the string);
//  - a method lookup (o:m): the line of the method name;
//  - an arithmetic, bitwise or concatenation operator, a unary operator: the operator's line (a chain
//    a .. b .. c concatenates at once, at the line of its last '..');
//  - a comparison: the line of the last token of its right operand;
//  - an index (t[k], t.k): the line of the last token consumed when its value is first needed, which depends
//    on the context: before a following '.', '[', ':' or call, at a binary operator, at a ',' in an expression
//    list, at the ')' of a parenthesized expression or argument list, at the end of a statement's expressions;
//  - a store (t[k] = v): the line of the last token of the assigned expressions; a function statement's store
//    happens at its 'function' line.
// `discharge` marks the points where an index's value is needed; the parser calls it where the reference
// implementation first needs the value, so lines match token for token.
#include "jkl/parse.h"

#include "jkl/interp.h"

#include <algorithm>
#include <ranges>
#include <utility>

namespace jitkc::jkl
{

namespace
{

constexpr int MAX_VARS = 200;
constexpr int MAX_UPVALS = 255;
constexpr int UNARY_PRIORITY = 12;

using BinPrio = std::pair<int, int>; // left and right priority

class Parser
{
public:
    Parser(State* st, Chunk* ck, std::string_view src, const std::string& name)
        : _st(st)
        , _ck(ck)
        , _lx(src, name)
        , _short(chunkId(name))
    {
    }

    void mainFunc()
    {
        Proto* f = newProto();
        f->vararg = true;
        f->lineDefined = 0;
        FuncState fs;
        openFunc(fs, f);
        f->ups.push_back(UpDesc{.name = "_ENV", .fromLocal = false, .var = nullptr, .index = 0});
        f->body = newBlock();
        _cur = f->body;
        _lx.next();
        statList();
        check(TK_EOS);
        closeFunc();
        _ck->main = f;
    }

private:
    struct BlockCnt
    {
        BlockCnt* prev = nullptr;
        size_t nactive = 0;
        bool isLoop = false;
    };
    struct FuncState
    {
        FuncState* prev = nullptr;
        Proto* f = nullptr;
        BlockCnt* bl = nullptr;
        std::vector<LocalVar*> actives; // active locals, slot order
        int pendingVars = 0; // declared, not yet active
        int firstBreakLine = -1; // a break outside every loop (an error when the function closes)
    };

    // ---- nodes
    Expr* newExpr(EK k)
    {
        Expr& e = _ck->exprs.emplace_back();
        e.k = k;
        return &e;
    }
    Stat* newStat(SK k, int line)
    {
        Stat& s = _ck->stats.emplace_back();
        s.k = k;
        s.line = line;
        return &s;
    }
    Block* newBlock()
    {
        return &_ck->blocks.emplace_back();
    }
    Proto* newProto()
    {
        Proto& p = _ck->protos.emplace_back();
        p.source = _lx.source();
        p.shortSrc = _short;
        return &p;
    }
    Expr* strConst(const std::string& s)
    {
        Expr* e = newExpr(EK::STR);
        e->sval = _st->newString(s);
        return e;
    }

    // ---- lexer helpers
    [[noreturn]] void errorExpected(int tok)
    {
        _lx.syntaxError(Lexer::tokenName(tok) + " expected");
    }
    void check(int tok)
    {
        if(_lx.t().tok != tok)
        {
            errorExpected(tok);
        }
    }
    void checkNext(int tok)
    {
        check(tok);
        _lx.next();
    }
    bool testNext(int tok)
    {
        if(_lx.t().tok == tok)
        {
            _lx.next();
            return true;
        }
        return false;
    }
    void checkMatch(int what, int who, int where)
    {
        if(!testNext(what))
        {
            if(where == _lx.line())
            {
                errorExpected(what);
            }
            _lx.syntaxError(Lexer::tokenName(what) + " expected (to close " + Lexer::tokenName(who)
                            + " at line " + std::to_string(where) + ")");
        }
    }
    std::string checkName()
    {
        check(TK_NAME);
        std::string s = _lx.t().text;
        _lx.next();
        return s;
    }
    void checkCondition(bool c, const char* msg)
    {
        if(!c)
        {
            _lx.syntaxError(msg);
        }
    }
    bool blockFollow(bool withUntil) const
    {
        switch(_lx.t().tok)
        {
        case TK_ELSE:
        case TK_ELSEIF:
        case TK_END:
        case TK_EOS:
            return true;
        case TK_UNTIL:
            return withUntil;
        default:
            return false;
        }
    }
    void enterLevel()
    {
        _st->enterCLevel();
    }
    void leaveLevel()
    {
        _st->leaveCLevel();
    }

    // ---- functions and scopes
    void openFunc(FuncState& fs, Proto* f)
    {
        fs.prev = _fs;
        fs.f = f;
        _fs = &fs;
        _fs->bl = nullptr;
        enterBlock(_funcBlock.emplace_back(), false);
    }
    void closeFunc()
    {
        leaveBlock();
        _funcBlock.pop_back();
        if(_fs->firstBreakLine >= 0)
        {
            _lx.error("break outside loop at line " + std::to_string(_fs->firstBreakLine), 0);
        }
        _fs = _fs->prev;
    }
    void enterBlock(BlockCnt& bl, bool isLoop)
    {
        bl.prev = _fs->bl;
        bl.nactive = _fs->actives.size();
        bl.isLoop = isLoop;
        _fs->bl = &bl;
    }
    void leaveBlock()
    {
        _fs->actives.resize(_fs->bl->nactive);
        _fs->bl = _fs->bl->prev;
    }
    [[noreturn]] void errorLimit(int limit, const char* what)
    {
        const int line = _fs->f->lineDefined;
        const std::string where
            = line == 0 ? std::string("main function") : "function at line " + std::to_string(line);
        _lx.syntaxError("too many " + std::string(what) + " (limit is " + std::to_string(limit)
                        + ") in " + where);
    }
    LocalVar* newLocal(const std::string& name)
    {
        if(static_cast<int>(_fs->actives.size()) + _fs->pendingVars + 1 > MAX_VARS)
        {
            errorLimit(MAX_VARS, "local variables");
        }
        LocalVar& v = _ck->vars.emplace_back();
        v.name = name;
        v.slot = static_cast<int>(_fs->actives.size()) + _fs->pendingVars;
        ++_fs->pendingVars;
        _fs->f->maxSlots = std::max(_fs->f->maxSlots, v.slot + 1);
        return &v;
    }
    void activate(const std::vector<LocalVar*>& vars)
    {
        for(LocalVar* v : vars)
        {
            _fs->actives.push_back(v);
        }
        _fs->pendingVars -= static_cast<int>(vars.size());
    }

    // Resolves `name` in function `fs`: a local (returns it), an upvalue (sets up), or nothing.
    static LocalVar* findLocal(FuncState* fs, const std::string& name)
    {
        const auto innermostFirst = fs->actives | std::views::reverse;
        const auto it = std::ranges::find_if(innermostFirst,
                                             [&](const LocalVar* v) { return v->name == name; });
        return it == innermostFirst.end() ? nullptr : *it;
    }
    static int findUpval(FuncState* fs, const std::string& name)
    {
        const auto& ups = fs->f->ups;
        const auto it = std::ranges::find_if(ups, [&](const UpDesc& u) { return u.name == name; });
        return it == ups.end() ? -1 : static_cast<int>(it - ups.begin());
    }
    int newUpval(FuncState* fs, UpDesc d)
    {
        if(fs->f->ups.size() + 1 > static_cast<size_t>(MAX_UPVALS))
        {
            FuncState* save = _fs;
            _fs = fs;
            errorLimit(MAX_UPVALS, "upvalues");
            _fs = save;
        }
        fs->f->ups.push_back(std::move(d));
        return static_cast<int>(fs->f->ups.size()) - 1;
    }
    // Returns: 1 = local (*var), 2 = upvalue (*up), 0 = global.
    int resolve(FuncState* fs, const std::string& name, LocalVar** var, int* up)
    {
        if(fs == nullptr)
        {
            return 0;
        }
        if(LocalVar* v = findLocal(fs, name))
        {
            *var = v;
            return 1;
        }
        int idx = findUpval(fs, name);
        if(idx < 0)
        {
            LocalVar* pv = nullptr;
            int pu = -1;
            const int r = resolve(fs->prev, name, &pv, &pu);
            if(r == 0)
            {
                return 0;
            }
            if(r == 1)
            {
                pv->captured = true;
                idx = newUpval(fs, UpDesc{.name = name, .fromLocal = true, .var = pv, .index = 0});
            }
            else
            {
                idx = newUpval(
                    fs, UpDesc{.name = name, .fromLocal = false, .var = nullptr, .index = pu});
            }
        }
        *up = idx;
        return 2;
    }
    Expr* varRef(const std::string& name)
    {
        LocalVar* v = nullptr;
        int up = -1;
        const int r = resolve(_fs, name, &v, &up);
        if(r == 1)
        {
            Expr* e = newExpr(EK::LOCAL);
            e->var = v;
            return e;
        }
        if(r == 2)
        {
            Expr* e = newExpr(EK::UPVAL);
            e->up = up;
            e->upName = _fs->f->ups[static_cast<size_t>(up)].name;
            return e;
        }
        return nullptr;
    }
    Expr* singleVar()
    {
        const std::string name = checkName();
        if(Expr* e = varRef(name))
        {
            return e;
        }
        Expr* env = varRef("_ENV");
        Expr* e = newExpr(EK::INDEX);
        e->a = env;
        e->b = strConst(name);
        return e;
    }

    // The value of `e` is needed now (see the top of this file).
    void discharge(Expr* e)
    {
        if(e->k == EK::INDEX && !e->lineSet)
        {
            e->line = _lx.lastLine();
            e->lineSet = true;
        }
    }
    Expr* index(Expr* obj, Expr* key)
    {
        Expr* e = newExpr(EK::INDEX);
        e->a = obj;
        e->b = key;
        return e;
    }

    // ---- statements
    void statList()
    {
        while(!blockFollow(true))
        {
            if(_lx.t().tok == TK_RETURN)
            {
                statement();
                return; // 'return' must be the last statement
            }
            statement();
        }
    }
    Block* block()
    {
        BlockCnt bl;
        enterBlock(bl, false);
        Block* b = parseBlockBody();
        leaveBlock();
        return b;
    }
    Block* parseBlockBody()
    {
        Block* saved = _cur;
        Block* b = newBlock();
        _cur = b;
        statList();
        _cur = saved;
        return b;
    }
    void add(Stat* s)
    {
        _cur->stats.push_back(s);
    }

    void statement()
    {
        const int line = _lx.line();
        enterLevel();
        switch(_lx.t().tok)
        {
        case ';':
            _lx.next();
            break;
        case TK_IF:
            ifStat(line);
            break;
        case TK_WHILE:
            whileStat(line);
            break;
        case TK_DO:
        {
            _lx.next();
            Stat* s = newStat(SK::DO, line);
            s->blocks.push_back(block());
            checkMatch(TK_END, TK_DO, line);
            add(s);
            break;
        }
        case TK_FOR:
            forStat(line);
            break;
        case TK_REPEAT:
            repeatStat(line);
            break;
        case TK_FUNCTION:
            funcStat(line);
            break;
        case TK_LOCAL:
            _lx.next();
            if(testNext(TK_FUNCTION))
            {
                localFunc();
            }
            else
            {
                localStat();
            }
            break;
        case TK_DBCOLON:
            _lx.syntaxError("labels ('::name::') are not part of jkl");
        case TK_RETURN:
            _lx.next();
            retStat();
            break;
        case TK_BREAK:
        {
            const int bl = _lx.line();
            _lx.next();
            breakStat(bl);
            break;
        }
        case TK_GOTO:
            _lx.syntaxError("'goto' is not part of jkl");
        default:
            exprStat();
            break;
        }
        leaveLevel();
    }

    void breakStat(int line)
    {
        bool inLoop = false;
        for(BlockCnt* b = _fs->bl; b != nullptr; b = b->prev)
        {
            inLoop = inLoop || b->isLoop;
        }
        if(!inLoop && _fs->firstBreakLine < 0)
        {
            _fs->firstBreakLine = line;
        }
        add(newStat(SK::BREAK, line));
    }

    Expr* cond()
    {
        Expr* e = expr();
        discharge(e);
        return e;
    }

    void ifStat(int line)
    {
        Stat* s = newStat(SK::IF, line);
        testThenBlock(s);
        while(_lx.t().tok == TK_ELSEIF)
        {
            testThenBlock(s);
        }
        if(testNext(TK_ELSE))
        {
            s->blocks.push_back(block());
        }
        checkMatch(TK_END, TK_IF, line);
        add(s);
    }
    void testThenBlock(Stat* s)
    {
        _lx.next(); // IF or ELSEIF
        Expr* c = expr();
        checkNext(TK_THEN);
        discharge(c); // the condition is tested after 'then'
        s->exprs.push_back(c);
        BlockCnt bl;
        enterBlock(bl, false);
        Block* b = parseBlockBody();
        leaveBlock();
        s->blocks.push_back(b);
    }

    void whileStat(int line)
    {
        _lx.next();
        Stat* s = newStat(SK::WHILE, line);
        s->cond = cond();
        BlockCnt bl;
        enterBlock(bl, true);
        checkNext(TK_DO);
        s->blocks.push_back(block());
        s->line2 = _lx.lastLine(); // the jump back
        checkMatch(TK_END, TK_WHILE, line);
        leaveBlock();
        add(s);
    }

    void repeatStat(int line)
    {
        Stat* s = newStat(SK::REPEAT, line);
        BlockCnt loop;
        BlockCnt scope;
        enterBlock(loop, true);
        enterBlock(scope, false);
        _lx.next();
        Block* saved = _cur;
        Block* b = newBlock();
        _cur = b;
        statList();
        _cur = saved;
        checkMatch(TK_UNTIL, TK_REPEAT, line);
        s->cond = cond(); // sees the body's locals
        s->line2 = _lx.lastLine();
        leaveBlock();
        leaveBlock();
        s->blocks.push_back(b);
        add(s);
    }

    Expr* exp1()
    {
        Expr* e = expr();
        discharge(e);
        return e;
    }

    void forStat(int line)
    {
        BlockCnt bl;
        enterBlock(bl, true);
        _lx.next();
        const std::string name = checkName();
        switch(_lx.t().tok)
        {
        case '=':
            forNum(name, line);
            break;
        case ',':
        case TK_IN:
            forList(name);
            break;
        default:
            _lx.syntaxError("'=' or 'in' expected");
        }
        checkMatch(TK_END, TK_FOR, line);
        leaveBlock();
    }

    void forNum(const std::string& name, int line)
    {
        Stat* s = newStat(SK::NUMFOR, line);
        const std::vector<LocalVar*> hidden
            = {newLocal("(for state)"), newLocal("(for state)"), newLocal("(for state)")};
        LocalVar* v = newLocal(name);
        checkNext('=');
        s->exprs.push_back(exp1());
        checkNext(',');
        s->exprs.push_back(exp1());
        if(testNext(','))
        {
            s->exprs.push_back(exp1());
        }
        activate(hidden);
        s->vars.push_back(v);
        forBody(s, 1);
        add(s);
    }

    void forList(const std::string& first)
    {
        Stat* s = newStat(SK::GENFOR, 0);
        const std::vector<LocalVar*> hidden = {newLocal("(for state)"),
                                               newLocal("(for state)"),
                                               newLocal("(for state)"),
                                               newLocal("(for state)")};
        s->vars.push_back(newLocal(first));
        while(testNext(','))
        {
            s->vars.push_back(newLocal(checkName()));
        }
        checkNext(TK_IN);
        s->line = _lx.line(); // the iterator call
        s->exprs = explist();
        discharge(s->exprs.back());
        activate(hidden);
        forBody(s, static_cast<int>(s->vars.size()));
        add(s);
    }

    void forBody(Stat* s, int nvars)
    {
        checkNext(TK_DO);
        s->line2 = _lx.lastLine(); // the loop's preparation
        BlockCnt bl;
        enterBlock(bl, false);
        const std::vector<LocalVar*> vs(s->vars.begin(), s->vars.begin() + nvars);
        activate(vs);
        s->blocks.push_back(parseBlockBody());
        leaveBlock();
    }

    void funcStat(int line)
    {
        _lx.next(); // 'function'
        Expr* v = singleVar();
        bool isMethod = false;
        while(_lx.t().tok == '.')
        {
            v = fieldSel(v);
        }
        if(_lx.t().tok == ':')
        {
            isMethod = true;
            v = fieldSel(v);
        }
        Expr* f = body(isMethod, line);
        Stat* s = newStat(SK::ASSIGN, line); // the definition happens at the 'function' line
        s->lhs.push_back(v);
        s->exprs.push_back(f);
        add(s);
    }

    void localFunc()
    {
        LocalVar* v = newLocal(checkName());
        activate({v});
        Stat* s = newStat(SK::LOCALFUNC, _lx.line());
        s->vars.push_back(v);
        s->exprs.push_back(body(false, _lx.line()));
        add(s);
    }

    void localStat()
    {
        Stat* s = newStat(SK::LOCAL, 0);
        do
        {
            s->vars.push_back(newLocal(checkName()));
            if(_lx.t().tok == '<')
            {
                _lx.syntaxError("local attributes ('<const>', '<close>') are not part of jkl");
            }
        } while(testNext(','));
        if(testNext('='))
        {
            s->exprs = explist();
            discharge(s->exprs.back());
        }
        s->line = _lx.lastLine();
        activate(s->vars);
        add(s);
    }

    void retStat()
    {
        Stat* s = newStat(SK::RETURN, _lx.line());
        if(!blockFollow(true) && _lx.t().tok != ';')
        {
            s->exprs = explist();
            Expr* last = s->exprs.back();
            discharge(last);
            if(s->exprs.size() == 1 && (last->k == EK::CALL || last->k == EK::METHOD))
            {
                s->tail = true;
            }
        }
        testNext(';');
        add(s);
    }

    void exprStat()
    {
        Expr* v = suffixedExp();
        if(_lx.t().tok == '=' || _lx.t().tok == ',')
        {
            Stat* s = newStat(SK::ASSIGN, 0);
            s->lhs.push_back(v);
            checkCondition(isVar(v), "syntax error");
            while(testNext(','))
            {
                Expr* nv = suffixedExp();
                checkCondition(isVar(nv), "syntax error");
                s->lhs.push_back(nv);
                enterLevel();
            }
            checkNext('=');
            s->exprs = explist();
            discharge(s->exprs.back());
            s->line = _lx.lastLine();
            for(size_t i = 1; i < s->lhs.size(); ++i)
            {
                leaveLevel();
            }
            add(s);
        }
        else
        {
            checkCondition(v->k == EK::CALL || v->k == EK::METHOD, "syntax error");
            Stat* s = newStat(SK::CALL, 0);
            s->exprs.push_back(v);
            add(s);
        }
    }
    static bool isVar(const Expr* e)
    {
        return e->k == EK::LOCAL || e->k == EK::UPVAL || e->k == EK::INDEX;
    }

    // ---- functions
    Expr* body(bool isMethod, int line)
    {
        Proto* f = newProto();
        f->lineDefined = line;
        FuncState fs;
        openFunc(fs, f);
        Block* saved = _cur;
        checkNext('(');
        if(isMethod)
        {
            LocalVar* self = newLocal("self");
            activate({self});
            f->params.push_back(self);
        }
        parList(f);
        checkNext(')');
        Block* b = newBlock();
        _cur = b;
        statList();
        f->body = b;
        f->lastLineDefined = _lx.line();
        checkMatch(TK_END, TK_FUNCTION, line);
        _cur = saved;
        closeFunc();
        Expr* e = newExpr(EK::FUNC);
        e->fn = f;
        return e;
    }
    void parList(Proto* f)
    {
        std::vector<LocalVar*> ps;
        if(_lx.t().tok != ')')
        {
            do
            {
                switch(_lx.t().tok)
                {
                case TK_NAME:
                    ps.push_back(newLocal(checkName()));
                    break;
                case TK_DOTS:
                    _lx.next();
                    f->vararg = true;
                    break;
                default:
                    _lx.syntaxError("<name> or '...' expected");
                }
            } while(!f->vararg && testNext(','));
        }
        activate(ps);
        f->params.insert(f->params.end(), ps.begin(), ps.end());
    }

    // ---- expressions
    std::vector<Expr*> explist()
    {
        std::vector<Expr*> es;
        es.push_back(expr());
        while(testNext(','))
        {
            discharge(es.back());
            es.push_back(expr());
        }
        return es;
    }

    Expr* fieldSel(Expr* v)
    {
        discharge(v);
        _lx.next(); // '.' or ':'
        return index(v, strConst(checkName()));
    }

    Expr* yindex()
    {
        _lx.next(); // '['
        Expr* k = expr();
        discharge(k);
        checkNext(']');
        return k;
    }

    Expr* primaryExp()
    {
        switch(_lx.t().tok)
        {
        case '(':
        {
            const int line = _lx.line();
            _lx.next();
            Expr* inner = expr();
            checkMatch(')', '(', line);
            discharge(inner);
            Expr* e = newExpr(EK::PAREN);
            e->a = inner;
            return e;
        }
        case TK_NAME:
            return singleVar();
        default:
            _lx.syntaxError("unexpected symbol");
        }
    }

    Expr* suffixedExp()
    {
        Expr* v = primaryExp();
        for(;;)
        {
            switch(_lx.t().tok)
            {
            case '.':
                v = fieldSel(v);
                break;
            case '[':
            {
                discharge(v);
                Expr* k = yindex();
                v = index(v, k);
                break;
            }
            case ':':
            {
                _lx.next();
                const std::string name = checkName();
                discharge(v);
                Expr* m = newExpr(EK::METHOD);
                m->a = v;
                m->sval = _st->newString(name);
                m->selfLine = _lx.lastLine();
                funcArgs(m);
                v = m;
                break;
            }
            case '(':
            case TK_STRING:
            case '{':
            {
                discharge(v);
                Expr* c = newExpr(EK::CALL);
                c->a = v;
                funcArgs(c);
                v = c;
                break;
            }
            default:
                return v;
            }
        }
    }

    void funcArgs(Expr* call)
    {
        const int line = _lx.line();
        switch(_lx.t().tok)
        {
        case '(':
            _lx.next();
            if(_lx.t().tok != ')')
            {
                call->args = explist();
            }
            checkMatch(')', '(', line);
            if(!call->args.empty())
            {
                discharge(call->args.back());
            }
            break;
        case '{':
            call->args.push_back(constructor());
            break;
        case TK_STRING:
            call->args.push_back(strConst(_lx.t().text));
            _lx.next();
            break;
        default:
            _lx.syntaxError("function arguments expected");
        }
        call->line = line;
    }

    Expr* constructor()
    {
        const int line = _lx.line();
        Expr* t = newExpr(EK::TABLE);
        t->items = &_ck->itemLists.emplace_back();
        checkNext('{');
        Expr* pending = nullptr; // a positional item whose value is not needed yet
        do
        {
            if(_lx.t().tok == '}')
            {
                break;
            }
            if(pending != nullptr)
            {
                discharge(pending);
                pending = nullptr;
            }
            if((_lx.t().tok == TK_NAME && _lx.lookahead() == '=') || _lx.t().tok == '[')
            {
                Expr* key = _lx.t().tok == TK_NAME ? strConst(checkName()) : yindex();
                checkNext('=');
                Expr* val = expr();
                discharge(val);
                t->items->push_back(TableItem{.key = key, .val = val, .line = _lx.lastLine()});
            }
            else
            {
                pending = expr();
                t->items->push_back(TableItem{.key = nullptr, .val = pending, .line = 0});
                ++t->npositional;
            }
        } while(testNext(',') || testNext(';'));
        checkMatch('}', '{', line);
        if(pending != nullptr)
        {
            discharge(pending);
        }
        return t;
    }

    Expr* simpleExp()
    {
        Expr* e = nullptr;
        switch(_lx.t().tok)
        {
        case TK_FLT:
            e = newExpr(EK::FLT);
            e->fval = _lx.t().fval;
            break;
        case TK_INT:
            e = newExpr(EK::INT);
            e->ival = _lx.t().ival;
            break;
        case TK_STRING:
            e = strConst(_lx.t().text);
            break;
        case TK_NIL:
            e = newExpr(EK::NIL);
            break;
        case TK_TRUE:
            e = newExpr(EK::TRUE);
            break;
        case TK_FALSE:
            e = newExpr(EK::FALSE);
            break;
        case TK_DOTS:
            checkCondition(_fs->f->vararg, "cannot use '...' outside a vararg function");
            e = newExpr(EK::VARARG);
            break;
        case '{':
            return constructor();
        case TK_FUNCTION:
            _lx.next();
            return body(false, _lx.line());
        default:
            return suffixedExp();
        }
        _lx.next();
        return e;
    }

    static bool unaryOp(int tok, Op& op)
    {
        switch(tok)
        {
        case TK_NOT:
            op = Op::NOT;
            return true;
        case '-':
            op = Op::NEG;
            return true;
        case '~':
            op = Op::BNOT;
            return true;
        case '#':
            op = Op::LEN;
            return true;
        default:
            return false;
        }
    }
    static bool binaryOp(int tok, Op& op, BinPrio& p)
    {
        switch(tok)
        {
        case '+':
            op = Op::ADD;
            p = {10, 10};
            return true;
        case '-':
            op = Op::SUB;
            p = {10, 10};
            return true;
        case '*':
            op = Op::MUL;
            p = {11, 11};
            return true;
        case '%':
            op = Op::MOD;
            p = {11, 11};
            return true;
        case '^':
            op = Op::POW;
            p = {14, 13};
            return true;
        case '/':
            op = Op::DIV;
            p = {11, 11};
            return true;
        case TK_IDIV:
            op = Op::IDIV;
            p = {11, 11};
            return true;
        case '&':
            op = Op::BAND;
            p = {6, 6};
            return true;
        case '|':
            op = Op::BOR;
            p = {4, 4};
            return true;
        case '~':
            op = Op::BXOR;
            p = {5, 5};
            return true;
        case TK_SHL:
            op = Op::SHL;
            p = {7, 7};
            return true;
        case TK_SHR:
            op = Op::SHR;
            p = {7, 7};
            return true;
        case TK_CONCAT:
            op = Op::CONCAT;
            p = {9, 8};
            return true;
        case TK_NE:
            op = Op::NE;
            p = {3, 3};
            return true;
        case TK_EQ:
            op = Op::EQ;
            p = {3, 3};
            return true;
        case '<':
            op = Op::LT;
            p = {3, 3};
            return true;
        case TK_LE:
            op = Op::LE;
            p = {3, 3};
            return true;
        case '>':
            op = Op::GT;
            p = {3, 3};
            return true;
        case TK_GE:
            op = Op::GE;
            p = {3, 3};
            return true;
        case TK_AND:
            op = Op::AND;
            p = {2, 2};
            return true;
        case TK_OR:
            op = Op::OR;
            p = {1, 1};
            return true;
        default:
            return false;
        }
    }

    static const Expr* unparen(const Expr* e)
    {
        while(e->k == EK::PAREN)
        {
            e = e->a;
        }
        return e;
    }

    // subexpr: (simpleexp | unop subexpr) { binop subexpr } with binop priority above `limit`. Returns the
    // expression; `nextOp`/`hasNext` report the first operator not consumed.
    Expr* subExpr(int limit)
    {
        enterLevel();
        Expr* v = nullptr;
        Op uop{};
        if(unaryOp(_lx.t().tok, uop))
        {
            const int line = _lx.line();
            _lx.next();
            Expr* operand = subExpr(UNARY_PRIORITY);
            discharge(operand);
            v = newExpr(EK::UNARY);
            v->op = uop;
            v->a = operand;
            v->line = line;
        }
        else
        {
            v = simpleExp();
        }
        Op op{};
        BinPrio p{};
        while(binaryOp(_lx.t().tok, op, p) && p.first > limit)
        {
            const int line = _lx.line();
            _lx.next();
            discharge(v); // the left operand is needed at the operator
            Expr* v2 = subExpr(p.second);
            discharge(v2);
            Expr* e = nullptr;
            switch(op)
            {
            case Op::AND:
            case Op::OR:
                e = newExpr(op == Op::AND ? EK::AND : EK::OR);
                break;
            case Op::EQ:
            case Op::NE:
            case Op::LT:
            case Op::LE:
            case Op::GT:
            case Op::GE:
                e = newExpr(EK::CMP);
                e->line = _lx.lastLine();
                break;
            case Op::CONCAT:
            {
                e = newExpr(EK::CONCAT);
                e->args.push_back(v);
                const Expr* r = unparen(v2);
                if(r->k == EK::CONCAT)
                {
                    // one concatenation with the right operand's, at its line
                    e->args.insert(e->args.end(), r->args.begin(), r->args.end());
                    e->line = r->line;
                }
                else
                {
                    e->args.push_back(v2);
                    e->line = line;
                }
                break;
            }
            default:
                e = newExpr(EK::ARITH);
                e->line = line;
                break;
            }
            e->op = op;
            if(e->k != EK::CONCAT)
            {
                e->a = v;
                e->b = v2;
            }
            v = e;
        }
        leaveLevel();
        return v;
    }

    Expr* expr()
    {
        return subExpr(0);
    }

    State* _st;
    Chunk* _ck;
    Lexer _lx;
    std::string _short;
    FuncState* _fs = nullptr;
    Block* _cur = nullptr;
    std::deque<BlockCnt> _funcBlock;
};

} // namespace

void parseChunk(State* st, Chunk* chunk, std::string_view src, const std::string& chunkName)
{
    Parser p(st, chunk, src, chunkName);
    p.mainFunc();
}

} // namespace jitkc::jkl
