// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jkl lexer: Lua 5.4 lexical conventions (reference manual, section 3.1).
#pragma once

#include "jkl/object.h"

#include <string>
#include <string_view>

namespace jitkc::jkl
{

// Token codes: single characters are their own code (< 256); the rest follow.
constexpr int TK_FIRST = 257;
enum Tok : int
{
    TK_AND = 257,
    TK_BREAK,
    TK_DO,
    TK_ELSE,
    TK_ELSEIF,
    TK_END,
    TK_FALSE,
    TK_FOR,
    TK_FUNCTION,
    TK_GOTO,
    TK_IF,
    TK_IN,
    TK_LOCAL,
    TK_NIL,
    TK_NOT,
    TK_OR,
    TK_REPEAT,
    TK_RETURN,
    TK_THEN,
    TK_TRUE,
    TK_UNTIL,
    TK_WHILE,
    TK_IDIV,
    TK_CONCAT,
    TK_DOTS,
    TK_EQ,
    TK_GE,
    TK_LE,
    TK_NE,
    TK_SHL,
    TK_SHR,
    TK_DBCOLON,
    TK_EOS,
    TK_FLT,
    TK_INT,
    TK_NAME,
    TK_STRING
};

// A syntax error: the full message ("chunk:line: msg near 'tok'").
struct SyntaxError
{
    std::string msg;
};

struct Token
{
    int tok = TK_EOS;
    std::string text; // NAME / STRING contents
    int64_t ival = 0;
    double fval = 0;
    std::string raw; // the token as written, for "near" in messages (NAME, STRING, numerals)
};

// The short name of a chunk for messages ("@file" -> "file", "=name" -> "name", other text -> [string "..."]),
// shortened to at most 59 characters.
std::string chunkId(std::string_view source);

class Lexer
{
public:
    Lexer(std::string_view src, std::string chunkName);
    void next(); // advance to the next token
    int lookahead(); // the token after the current one
    const Token& t() const
    {
        return _t;
    }
    int line() const // the scanner's line (where the current token ends)
    {
        return _line;
    }
    int lastLine() const // the line of the last token consumed
    {
        return _lastLine;
    }
    const std::string& source() const
    {
        return _source;
    }
    // "chunk:line: msg near <token>" (token 0: no "near").
    [[noreturn]] void error(const std::string& msg, int token);
    [[noreturn]] void syntaxError(const std::string& msg)
    {
        error(msg, _t.tok);
    }
    std::string tokenText(int token) const; // "'end'", "<eof>", "'x'" ...
    static std::string tokenName(int token); // without the token's own text

private:
    int scan(Token& t);
    void advance()
    {
        ++_pos;
    }
    int cur() const
    {
        return _pos < _src.size() ? static_cast<unsigned char>(_src[_pos]) : -1;
    }
    void saveAdvance()
    {
        _buf.push_back(static_cast<char>(cur()));
        advance();
    }
    bool curIsNewline() const
    {
        return cur() == '\n' || cur() == '\r';
    }
    void newline();
    size_t skipSep();
    void readLongString(Token* t, size_t sep);
    void readString(int del, Token& t);
    int readNumeral(Token& t);
    void escCheck(bool ok, const char* msg);
    int hexDigitAt();
    unsigned long readUtf8Esc();

    std::string_view _src;
    size_t _pos = 0;
    int _line = 1;
    int _lastLine = 1;
    std::string _source;
    std::string _buf; // the current token's text as scanned
    Token _t;
    Token _ahead;
    bool _hasAhead = false;
};

} // namespace jitkc::jkl
