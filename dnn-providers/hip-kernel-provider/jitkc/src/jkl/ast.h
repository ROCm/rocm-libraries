// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jkl syntax tree. The parser resolves every name (local slot, upvalue index or global) and records, for each
// operation that can call a host function or fail, the source line diagnostics and IR locations name.
#pragma once

#include "jkl/object.h"

#include <deque>
#include <string>
#include <vector>

namespace jitkc::jkl
{

enum class Op : uint8_t
{
    // arithmetic and bitwise (metamethod order: the event names in interp.cpp)
    ADD,
    SUB,
    MUL,
    MOD,
    POW,
    DIV,
    IDIV,
    BAND,
    BOR,
    BXOR,
    SHL,
    SHR,
    // comparisons
    EQ,
    NE,
    LT,
    LE,
    GT,
    GE,
    // others
    CONCAT,
    AND,
    OR,
    NEG,
    BNOT,
    NOT,
    LEN
};

enum class EK : uint8_t
{
    NIL,
    TRUE,
    FALSE,
    VARARG,
    INT,
    FLT,
    STR,
    FUNC,
    TABLE,
    ARITH, // a op b (arithmetic, bitwise)
    CMP, // a op b (==, ~=, <, <=, >, >=)
    AND,
    OR,
    UNARY, // op a
    CONCAT, // args[0] .. args[1] .. ...
    LOCAL,
    UPVAL,
    INDEX, // a[b]
    CALL, // a(args)
    METHOD, // a:str(args)
    PAREN // (a): one value
};

struct LocalVar
{
    std::string name;
    int slot = 0;
    bool captured = false; // some closure uses it: the slot holds a cell
};

struct Proto;
struct TableItem;

struct Expr
{
    EK k = EK::NIL;
    Op op = Op::ADD;
    // The line the operation runs at (see parse.cpp): a call's line, an index's, an operator's.
    int line = 0;
    int selfLine = 0; // METHOD: the line of the method lookup
    bool lineSet = false; // INDEX: the line is final
    Expr* a = nullptr;
    Expr* b = nullptr;
    std::vector<Expr*> args;
    int64_t ival = 0;
    double fval = 0;
    Value sval; // STR constant; METHOD name
    LocalVar* var = nullptr; // LOCAL
    int up = -1; // UPVAL: index in the closure
    std::string upName; // UPVAL: its name
    Proto* fn = nullptr; // FUNC
    std::vector<TableItem>* items = nullptr; // TABLE
    int npositional = 0; // TABLE

    bool multi() const // may produce several values
    {
        return k == EK::CALL || k == EK::METHOD || k == EK::VARARG;
    }
};

struct TableItem
{
    Expr* key = nullptr; // null: positional
    Expr* val = nullptr;
    int line = 0; // record fields: the line of the store
};

enum class SK : uint8_t
{
    LOCAL,
    ASSIGN,
    CALL,
    DO,
    WHILE,
    REPEAT,
    IF,
    NUMFOR,
    GENFOR,
    LOCALFUNC,
    RETURN,
    BREAK
};

struct Block;

struct Stat
{
    SK k = SK::CALL;
    int line = 0; // assignment: the line of the stores; for: the 'for' line; return: tail call line
    int line2 = 0; // numeric for: the line of 'do'; while/repeat: the line of the loop's jump back
    std::vector<LocalVar*> vars; // LOCAL, LOCALFUNC, NUMFOR, GENFOR
    std::vector<Expr*> lhs; // ASSIGN targets
    std::vector<Expr*> exprs; // values; CALL: the call; IF: conditions; NUMFOR: start, limit, step
    std::vector<Block*>
        blocks; // DO/WHILE/REPEAT/NUMFOR/GENFOR: body; IF: one per condition (+ else)
    Expr* cond = nullptr; // WHILE, REPEAT
    bool tail = false; // RETURN of a single call
};

struct Block
{
    std::vector<Stat*> stats;
};

struct UpDesc
{
    std::string name;
    bool fromLocal = false; // the enclosing function's local (else its upvalue)
    LocalVar* var = nullptr;
    int index = 0; // the enclosing function's upvalue index
};

struct Proto
{
    std::vector<LocalVar*> params;
    bool vararg = false;
    Block* body = nullptr;
    int lineDefined = 0; // 0: the main chunk
    int lastLineDefined = 0;
    int maxSlots = 0;
    std::vector<UpDesc> ups;
    std::string source; // the chunk name ("@kernel.jitkc")
    std::string shortSrc; // chunkId(source)
};

// A parsed chunk: owns every node. Closures keep it alive.
struct Chunk : Obj
{
    std::deque<Expr> exprs;
    std::deque<Stat> stats;
    std::deque<Block> blocks;
    std::deque<Proto> protos;
    std::deque<LocalVar> vars;
    std::deque<std::vector<TableItem>> itemLists;
    Proto* main = nullptr;
};

} // namespace jitkc::jkl
