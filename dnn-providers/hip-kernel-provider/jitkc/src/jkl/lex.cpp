// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "jkl/lex.h"

#include "jkl/number.h"

#include <array>
#include <climits>

namespace jitkc::jkl
{

namespace
{

constexpr std::array<const char*, TK_STRING - TK_FIRST + 1> TOKEN_NAMES
    = {"and",      "break",    "do",        "else",   "elseif",  "end",   "false", "for",
       "function", "goto",     "if",        "in",     "local",   "nil",   "not",   "or",
       "repeat",   "return",   "then",      "true",   "until",   "while", "//",    "..",
       "...",      "==",       ">=",        "<=",     "~=",      "<<",    ">>",    "::",
       "<eof>",    "<number>", "<integer>", "<name>", "<string>"};

bool isAlpha(int c)
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}
bool isDigit(int c)
{
    return c >= '0' && c <= '9';
}
bool isAlnum(int c)
{
    return isAlpha(c) || isDigit(c);
}
bool isXDigit(int c)
{
    return isDigit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}
bool isSpaceChar(int c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r';
}
int hexValue(int c)
{
    return isDigit(c) ? c - '0' : (c | 0x20) - 'a' + 10;
}

// UTF-8 encoding of x (up to 0x7FFFFFFF, the original six-byte form).
std::string utf8Encode(unsigned long x)
{
    if(x < 0x80)
    {
        return std::string(1, static_cast<char>(x));
    }
    std::array<char, 8> buf{};
    int n = 0;
    unsigned long mfb = 0x3f; // largest value that fits in the first byte
    do
    {
        buf[7 - n++] = static_cast<char>(0x80 | (x & 0x3f));
        x >>= 6;
        mfb >>= 1;
    } while(x > mfb);
    buf[7 - n] = static_cast<char>((~mfb << 1) | x);
    ++n;
    return {buf.data() + 8 - n, static_cast<size_t>(n)};
}

} // namespace

std::string chunkId(std::string_view source)
{
    constexpr size_t BUFFLEN = 60;
    if(!source.empty() && source[0] == '=')
    {
        return std::string(source.substr(1, BUFFLEN - 1));
    }
    if(!source.empty() && source[0] == '@')
    {
        const std::string_view s = source.substr(1);
        if(s.size() <= BUFFLEN - 1)
        {
            return std::string(s);
        }
        return "..." + std::string(s.substr(s.size() - (BUFFLEN - 1 - 3)));
    }
    const size_t nl = source.find('\n');
    const size_t room = BUFFLEN - 15;
    std::string out = "[string \"";
    if(source.size() < room && nl == std::string_view::npos)
    {
        out += source;
    }
    else
    {
        size_t n = nl != std::string_view::npos ? nl : source.size();
        n = std::min(n, room);
        out += source.substr(0, n);
        out += "...";
    }
    return out + "\"]";
}

Lexer::Lexer(std::string_view src, std::string chunkName)
    : _src(src)
    , _source(std::move(chunkName))
{
}

std::string Lexer::tokenName(int token)
{
    if(token < TK_FIRST)
    {
        if(token >= 0x20 && token < 0x7f)
        {
            return std::string("'") + static_cast<char>(token) + "'";
        }
        return "'<\\" + std::to_string(token) + ">'";
    }
    const char* s = TOKEN_NAMES.at(static_cast<size_t>(token - TK_FIRST));
    if(token < TK_EOS)
    {
        return std::string("'") + s + "'";
    }
    return s;
}

std::string Lexer::tokenText(int token) const
{
    if(token == TK_NAME || token == TK_STRING || token == TK_FLT || token == TK_INT)
    {
        return "'" + _buf + "'";
    }
    return tokenName(token);
}

void Lexer::error(const std::string& msg, int token)
{
    std::string m = chunkId(_source) + ":" + std::to_string(_line) + ": " + msg;
    if(token != 0)
    {
        m += " near " + tokenText(token);
    }
    throw SyntaxError{std::move(m)};
}

void Lexer::newline()
{
    const int old = cur();
    advance();
    if(curIsNewline() && cur() != old)
    {
        advance(); // "\n\r" or "\r\n"
    }
    if(++_line >= INT_MAX)
    {
        error("chunk has too many lines", 0);
    }
}

// After a '[' or ']': counts '='s. 2 + count for a well-formed bracket, 1 for a lone bracket, 0 for a
// bracket with '='s but no second bracket.
size_t Lexer::skipSep()
{
    size_t count = 0;
    const int s = cur();
    saveAdvance();
    while(cur() == '=')
    {
        saveAdvance();
        ++count;
    }
    if(cur() == s)
    {
        return count + 2;
    }
    return count == 0 ? 1 : 0;
}

void Lexer::readLongString(Token* t, size_t sep)
{
    const int startLine = _line;
    saveAdvance(); // second '['
    if(curIsNewline())
    {
        newline(); // a first newline is skipped
    }
    for(;;)
    {
        const int c = cur();
        if(c == -1)
        {
            const std::string what = t != nullptr ? "string" : "comment";
            error("unfinished long " + what + " (starting at line " + std::to_string(startLine)
                      + ")",
                  TK_EOS);
        }
        if(c == ']')
        {
            if(skipSep() == sep)
            {
                saveAdvance(); // second ']'
                break;
            }
        }
        else if(c == '\n' || c == '\r')
        {
            _buf.push_back('\n');
            newline();
            if(t == nullptr)
            {
                _buf.clear(); // a comment keeps nothing
            }
        }
        else
        {
            if(t != nullptr)
            {
                saveAdvance();
            }
            else
            {
                advance();
            }
        }
    }
    if(t != nullptr)
    {
        t->text = _buf.substr(sep, _buf.size() - 2 * sep);
    }
}

void Lexer::escCheck(bool ok, const char* msg)
{
    if(!ok)
    {
        if(cur() != -1)
        {
            saveAdvance(); // the offending character, for the message
        }
        error(msg, TK_STRING);
    }
}

int Lexer::hexDigitAt()
{
    saveAdvance();
    escCheck(isXDigit(cur()), "hexadecimal digit expected");
    return hexValue(cur());
}

unsigned long Lexer::readUtf8Esc()
{
    size_t drop = 4; // '\', 'u', '{' and the first digit
    saveAdvance(); // 'u'
    escCheck(cur() == '{', "missing '{' in \\u{xxxx}");
    unsigned long r = static_cast<unsigned long>(hexDigitAt()); // at least one digit
    for(;;)
    {
        saveAdvance();
        if(!isXDigit(cur()))
        {
            break;
        }
        ++drop;
        escCheck(r <= (0x7FFFFFFFUL >> 4), "UTF-8 value too large");
        r = (r << 4) + static_cast<unsigned long>(hexValue(cur()));
    }
    escCheck(cur() == '}', "missing '}' in \\u{xxxx}");
    advance(); // '}'
    _buf.resize(_buf.size() - drop);
    return r;
}

void Lexer::readString(int del, Token& t)
{
    saveAdvance(); // the delimiter
    while(cur() != del)
    {
        switch(cur())
        {
        case -1:
            error("unfinished string", TK_EOS);
        case '\n':
        case '\r':
            error("unfinished string", TK_STRING);
        case '\\':
        {
            saveAdvance(); // keep the '\' for messages
            int c = 0;
            bool readNext = true; // c is the current character: consume it
            switch(cur())
            {
            case 'a':
                c = '\a';
                break;
            case 'b':
                c = '\b';
                break;
            case 'f':
                c = '\f';
                break;
            case 'n':
                c = '\n';
                break;
            case 'r':
                c = '\r';
                break;
            case 't':
                c = '\t';
                break;
            case 'v':
                c = '\v';
                break;
            case 'x':
            {
                int r = hexDigitAt();
                r = (r << 4) + hexDigitAt();
                _buf.resize(_buf.size() - 2); // the saved "x" and first digit
                c = r;
                break;
            }
            case 'u':
            {
                const std::string u = utf8Encode(readUtf8Esc());
                _buf += u;
                continue;
            }
            case '\n':
            case '\r':
                newline();
                c = '\n';
                readNext = false;
                break;
            case '\\':
            case '"':
            case '\'':
                c = cur();
                break;
            case -1:
                continue; // "unfinished string" next round
            case 'z':
            {
                _buf.pop_back(); // the '\'
                advance();
                while(isSpaceChar(cur()))
                {
                    if(curIsNewline())
                    {
                        newline();
                    }
                    else
                    {
                        advance();
                    }
                }
                continue;
            }
            default:
            {
                escCheck(isDigit(cur()), "invalid escape sequence");
                int r = 0;
                size_t i = 0;
                for(; i < 3 && isDigit(cur()); ++i)
                {
                    r = 10 * r + cur() - '0';
                    saveAdvance();
                }
                escCheck(r <= UCHAR_MAX, "decimal escape too large");
                _buf.resize(_buf.size() - i);
                c = r;
                readNext = false;
                break;
            }
            }
            if(readNext)
            {
                advance();
            }
            _buf.back() = static_cast<char>(c); // replaces the '\'
            break;
        }
        default:
            saveAdvance();
        }
    }
    saveAdvance(); // closing delimiter
    t.text = _buf.substr(1, _buf.size() - 2);
}

int Lexer::readNumeral(Token& t)
{
    const char* expo = "Ee";
    const int first = cur();
    saveAdvance();
    if(first == '0' && (cur() == 'x' || cur() == 'X'))
    {
        saveAdvance();
        expo = "Pp";
    }
    for(;;)
    {
        if(cur() == expo[0] || cur() == expo[1])
        {
            saveAdvance();
            if(cur() == '-' || cur() == '+')
            {
                saveAdvance();
            }
        }
        else if(isXDigit(cur()) || cur() == '.')
        {
            saveAdvance();
        }
        else
        {
            break;
        }
    }
    if(isAlpha(cur()))
    {
        saveAdvance(); // a numeral touching a letter: force an error
    }
    Value v;
    if(!textToNumber(_buf, v))
    {
        error("malformed number", TK_FLT);
    }
    if(v.isInt())
    {
        t.ival = v.i();
        return TK_INT;
    }
    t.fval = v.n();
    return TK_FLT;
}

int Lexer::scan(Token& t)
{
    _buf.clear();
    for(;;)
    {
        const int c = cur();
        switch(c)
        {
        case '\n':
        case '\r':
            newline();
            break;
        case ' ':
        case '\f':
        case '\t':
        case '\v':
            advance();
            break;
        case '-':
        {
            advance();
            if(cur() != '-')
            {
                return '-';
            }
            advance();
            if(cur() == '[')
            {
                const size_t sep = skipSep();
                _buf.clear();
                if(sep >= 2)
                {
                    readLongString(nullptr, sep);
                    _buf.clear();
                    break;
                }
            }
            while(!curIsNewline() && cur() != -1)
            {
                advance();
            }
            break;
        }
        case '[':
        {
            const size_t sep = skipSep();
            if(sep >= 2)
            {
                readLongString(&t, sep);
                return TK_STRING;
            }
            if(sep == 0)
            {
                error("invalid long string delimiter", TK_STRING);
            }
            return '[';
        }
        case '=':
            advance();
            if(cur() == '=')
            {
                advance();
                return TK_EQ;
            }
            return '=';
        case '<':
            advance();
            if(cur() == '=')
            {
                advance();
                return TK_LE;
            }
            if(cur() == '<')
            {
                advance();
                return TK_SHL;
            }
            return '<';
        case '>':
            advance();
            if(cur() == '=')
            {
                advance();
                return TK_GE;
            }
            if(cur() == '>')
            {
                advance();
                return TK_SHR;
            }
            return '>';
        case '/':
            advance();
            if(cur() == '/')
            {
                advance();
                return TK_IDIV;
            }
            return '/';
        case '~':
            advance();
            if(cur() == '=')
            {
                advance();
                return TK_NE;
            }
            return '~';
        case ':':
            advance();
            if(cur() == ':')
            {
                advance();
                return TK_DBCOLON;
            }
            return ':';
        case '"':
        case '\'':
            readString(c, t);
            return TK_STRING;
        case '.':
            saveAdvance();
            if(cur() == '.')
            {
                saveAdvance();
                if(cur() == '.')
                {
                    saveAdvance();
                    return TK_DOTS;
                }
                return TK_CONCAT;
            }
            if(!isDigit(cur()))
            {
                return '.';
            }
            return readNumeral(t);
        case -1:
            return TK_EOS;
        default:
            if(isDigit(c))
            {
                return readNumeral(t);
            }
            if(isAlpha(c))
            {
                do
                {
                    saveAdvance();
                } while(isAlnum(cur()));
                for(int k = TK_AND; k <= TK_WHILE; ++k)
                {
                    if(_buf == TOKEN_NAMES.at(static_cast<size_t>(k - TK_FIRST)))
                    {
                        return k;
                    }
                }
                t.text = _buf;
                return TK_NAME;
            }
            advance();
            return c;
        }
    }
}

void Lexer::next()
{
    _lastLine = _line;
    if(_hasAhead)
    {
        _t = std::move(_ahead);
        _hasAhead = false;
        return;
    }
    _t = Token{};
    _t.tok = scan(_t);
    _t.raw = _buf;
}

int Lexer::lookahead()
{
    _ahead = Token{};
    _ahead.tok = scan(_ahead);
    _ahead.raw = _buf;
    _hasAhead = true;
    return _ahead.tok;
}

} // namespace jitkc::jkl
