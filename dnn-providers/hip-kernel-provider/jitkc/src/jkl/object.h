// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jkl, jitkc's kernel language: values and objects.
//
// A value is nil, a boolean, an integer (int64), a float (double), a light pointer, a host function, or a
// reference to a counted object: string, table, closure, upvalue cell, userdata or chunk. Objects are freed when
// their count drops to zero; the few reference cycles a kernel builds (a table that is its own __index, a recursive
// local function) live until the state closes, which frees every object it still owns. All object memory comes
// from the state's allocator, so the host's memory budget counts it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>

namespace jitkc::jkl
{

class State;
struct Obj;
struct Str;
struct Table;
struct Closure;
struct Userdata;
using HostFn = int (*)(State*);

enum class Tag : uint8_t
{
    NIL,
    FALSE,
    TRUE,
    INT,
    FLOAT,
    LIGHT, // light userdata (a host pointer)
    HOSTFN, // host (C) function
    STR,
    TABLE,
    CLOSURE,
    USERDATA,
    CELL, // an upvalue cell; only in a frame slot, never a language value
    CHUNK // a parsed chunk; only held by closures
};

// Value kinds as the embedding API numbers them (none = -1).
enum class Kind : int8_t
{
    NONE = -1,
    NIL = 0,
    BOOLEAN = 1,
    LIGHT = 2,
    NUMBER = 3,
    STRING = 4,
    TABLE = 5,
    FUNCTION = 6,
    USERDATA = 7
};

struct Obj
{
    State* st = nullptr;
    uint32_t refs = 0;
    Tag tag = Tag::NIL;
    size_t bytes = 0; // bytes taken from the allocator for this object (header + inline data)
    Obj* gcPrev = nullptr; // every live object, so the state can free cycles when it closes
    Obj* gcNext = nullptr;
};

void releaseObj(Obj* o); // count reached zero

class Value
{
public:
    Value() = default;
    Value(const Value& v)
        : _tag(v._tag)
        , _u(v._u)
    {
        retain();
    }
    Value(Value&& v) noexcept
        : _tag(v._tag)
        , _u(v._u)
    {
        v._tag = Tag::NIL;
    }
    ~Value()
    {
        release();
    }
    Value& operator=(const Value& v)
    {
        if(this != &v)
        {
            Value tmp(v);
            swap(tmp);
        }
        return *this;
    }
    Value& operator=(Value&& v) noexcept
    {
        if(this != &v)
        {
            release();
            _tag = v._tag;
            _u = v._u;
            v._tag = Tag::NIL;
        }
        return *this;
    }
    void swap(Value& v) noexcept
    {
        std::swap(_tag, v._tag);
        std::swap(_u, v._u);
    }

    static Value boolean(bool b)
    {
        Value v;
        v._tag = b ? Tag::TRUE : Tag::FALSE;
        return v;
    }
    static Value integer(int64_t i)
    {
        Value v;
        v._tag = Tag::INT;
        v._u.i = i;
        return v;
    }
    static Value number(double n)
    {
        Value v;
        v._tag = Tag::FLOAT;
        v._u.n = n;
        return v;
    }
    static Value light(void* p)
    {
        Value v;
        v._tag = Tag::LIGHT;
        v._u.p = p;
        return v;
    }
    static Value hostFn(HostFn f)
    {
        Value v;
        v._tag = Tag::HOSTFN;
        v._u.f = f;
        return v;
    }
    static Value object(Obj* o) // takes a new reference
    {
        Value v;
        v._tag = o->tag;
        v._u.o = o;
        ++o->refs;
        return v;
    }

    Tag tag() const
    {
        return _tag;
    }
    Kind kind() const;
    bool isNil() const
    {
        return _tag == Tag::NIL;
    }
    bool truthy() const
    {
        return _tag != Tag::NIL && _tag != Tag::FALSE;
    }
    bool isInt() const
    {
        return _tag == Tag::INT;
    }
    bool isFloat() const
    {
        return _tag == Tag::FLOAT;
    }
    bool isNumber() const
    {
        return _tag == Tag::INT || _tag == Tag::FLOAT;
    }
    bool isStr() const
    {
        return _tag == Tag::STR;
    }
    bool isTable() const
    {
        return _tag == Tag::TABLE;
    }
    bool isFunction() const
    {
        return _tag == Tag::CLOSURE || _tag == Tag::HOSTFN;
    }
    bool isObj() const
    {
        return _tag >= Tag::STR;
    }
    int64_t i() const
    {
        return _u.i;
    }
    double n() const
    {
        return _u.n;
    }
    double num() const // a number as a float
    {
        return _tag == Tag::INT ? static_cast<double>(_u.i) : _u.n;
    }
    void* p() const
    {
        return _u.p;
    }
    HostFn fn() const
    {
        return _u.f;
    }
    Obj* obj() const
    {
        return _u.o;
    }
    Str* str() const;
    Table* table() const;
    Closure* closure() const;
    Userdata* userdata() const;
    // Identity of a reference value (for raw equality and table keys).
    const void* identity() const
    {
        if(isObj())
        {
            return _u.o;
        }
        if(_tag == Tag::HOSTFN)
        {
            return reinterpret_cast<const void*>(_u.f);
        }
        return _u.p;
    }

private:
    void retain() const
    {
        if(isObj())
        {
            ++_u.o->refs;
        }
    }
    void release()
    {
        if(isObj() && --_u.o->refs == 0)
        {
            releaseObj(_u.o);
        }
        _tag = Tag::NIL;
    }

    Tag _tag = Tag::NIL;
    union U
    {
        int64_t i;
        double n;
        void* p;
        HostFn f;
        Obj* o;
    } _u{.i = 0};
};

// Allocator over the state's budgeted allocator, for the containers objects own.
template <class T>
struct StateAlloc
{
    using value_type = T;
    State* st;
    explicit StateAlloc(State* s)
        : st(s)
    {
    }
    template <class U>
    explicit StateAlloc(const StateAlloc<U>& o)
        : st(o.st)
    {
    }
    T* allocate(size_t n);
    void deallocate(T* p, size_t n) noexcept;
    template <class U>
    bool operator==(const StateAlloc<U>& o) const
    {
        return st == o.st;
    }
};
template <class T>
using SVec = std::vector<T, StateAlloc<T>>;

struct Str : Obj
{
    size_t len = 0;
    size_t hash = 0;
    char* data() // the bytes follow the header, NUL-terminated
    {
        return reinterpret_cast<char*>(this + 1);
    }
    const char* data() const
    {
        return reinterpret_cast<const char*>(this + 1);
    }
    std::string_view view() const
    {
        return {data(), len};
    }
};

struct Cell : Obj
{
    Value v;
};

// A table: an array part for the keys 1..n and an insertion-ordered hash part for every other key. Iteration
// (next) visits the array part in order, then the hash part in insertion order.
struct Table : Obj
{
    struct Node
    {
        Value key;
        Value val;
    };
    explicit Table(State* s)
        : arr(StateAlloc<Value>(s))
        , nodes(StateAlloc<Node>(s))
        , index(StateAlloc<int32_t>(s))
    {
    }
    SVec<Value> arr;
    SVec<Node> nodes;
    SVec<int32_t> index; // open addressing over nodes; -1 = empty; size 0 or a power of two
    size_t liveNodes = 0; // nodes with a non-nil value
    Table* meta = nullptr; // counted reference

    Value get(const Value& key) const;
    Value getInt(int64_t k) const;
    Value getStr(const Str* k) const;
    // Raw set. Errors (nil or NaN key) are the caller's: see State::rawSet.
    void set(const Value& key, Value val);
    int64_t border() const; // the length operator without __len
    // next(): the key/value after `key` (nil = first). Returns false at the end; throws for a key not in the table.
    bool next(const Value& key, Value& k, Value& v) const;
    int64_t findNode(const Value& key) const;

    void migrate(); // moves hash keys that continue the array part into it

private:
    void rehash(size_t want);
};

struct Userdata : Obj
{
    Table* meta = nullptr; // counted reference
    size_t size = 0;
    void* data()
    {
        return this + 1;
    }
};

struct Proto;
struct Chunk;

struct Closure : Obj
{
    const Proto* proto = nullptr;
    Chunk* chunk = nullptr; // counted: keeps the syntax tree alive
    std::vector<Cell*> up; // counted references
};

inline Str* Value::str() const
{
    return static_cast<Str*>(_u.o);
}
inline Table* Value::table() const
{
    return static_cast<Table*>(_u.o);
}
inline Closure* Value::closure() const
{
    return static_cast<Closure*>(_u.o);
}
inline Userdata* Value::userdata() const
{
    return static_cast<Userdata*>(_u.o);
}

inline Kind Value::kind() const
{
    switch(_tag)
    {
    case Tag::NIL:
        return Kind::NIL;
    case Tag::FALSE:
    case Tag::TRUE:
        return Kind::BOOLEAN;
    case Tag::INT:
    case Tag::FLOAT:
        return Kind::NUMBER;
    case Tag::LIGHT:
        return Kind::LIGHT;
    case Tag::HOSTFN:
    case Tag::CLOSURE:
        return Kind::FUNCTION;
    case Tag::STR:
        return Kind::STRING;
    case Tag::TABLE:
        return Kind::TABLE;
    case Tag::USERDATA:
        return Kind::USERDATA;
    default:
        return Kind::NONE;
    }
}

// String hash (FNV-1a), also the table hash of a string key.
inline size_t strHash(std::string_view s)
{
    uint64_t h = 1469598103934665603ULL;
    for(const char c : s)
    {
        h ^= static_cast<unsigned char>(c);
        h *= 1099511628211ULL;
    }
    return static_cast<size_t>(h);
}

// Raw equality (no __eq): numbers by value (an integer equals the float of the same value), strings by content,
// everything else by identity.
bool rawEqual(const Value& a, const Value& b);

} // namespace jitkc::jkl
