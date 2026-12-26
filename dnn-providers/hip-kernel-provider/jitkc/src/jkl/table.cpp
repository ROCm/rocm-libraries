// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jkl tables. The array part holds the keys 1..n (it may end in nils: a constructor stores its items there,
// nil or not); every other key is in the hash part, which keeps insertion order. A key 1 past the array's end
// appends to it, and keys that then continue the sequence move over from the hash part, so the array part
// grows with a sequence however it is built.
#include "jkl/interp.h"
#include "jkl/number.h"

#include <bit>
#include <cmath>

namespace jitkc::jkl
{

namespace
{

size_t mix(uint64_t x)
{
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return static_cast<size_t>(x);
}

size_t keyHash(const Value& k)
{
    switch(k.tag())
    {
    case Tag::INT:
        return mix(static_cast<uint64_t>(k.i()));
    case Tag::FLOAT:
        return mix(std::bit_cast<uint64_t>(k.n()));
    case Tag::STR:
        return k.str()->hash;
    case Tag::TRUE:
        return 1;
    case Tag::FALSE:
        return 2;
    default:
        return mix(reinterpret_cast<uintptr_t>(k.identity()));
    }
}

bool keyEq(const Value& a, const Value& b)
{
    if(a.tag() != b.tag())
    {
        return false;
    }
    switch(a.tag())
    {
    case Tag::INT:
        return a.i() == b.i();
    case Tag::FLOAT:
        return a.n() == b.n();
    case Tag::STR:
        return a.obj() == b.obj()
               || (a.str()->len == b.str()->len
                   && std::memcmp(a.str()->data(), b.str()->data(), a.str()->len) == 0);
    case Tag::TRUE:
    case Tag::FALSE:
    case Tag::NIL:
        return true;
    default:
        return a.identity() == b.identity();
    }
}

// A float key with an integer value is that integer.
Value normKey(const Value& k)
{
    int64_t i = 0;
    if(k.isFloat() && floatToInt(k.n(), i, F2I::EXACT))
    {
        return Value::integer(i);
    }
    return k;
}

} // namespace

bool rawEqual(const Value& a, const Value& b)
{
    if(a.isNumber() && b.isNumber())
    {
        if(a.isInt() && b.isInt())
        {
            return a.i() == b.i();
        }
        if(a.isFloat() && b.isFloat())
        {
            return a.n() == b.n();
        }
        // an integer and a float: equal when the float has exactly that integer value
        int64_t x = 0;
        return floatToInt(a.isFloat() ? a.n() : b.n(), x, F2I::EXACT)
               && x == (a.isInt() ? a.i() : b.i());
    }
    return keyEq(a, b);
}

int64_t Table::findNode(const Value& key) const
{
    if(index.empty())
    {
        return -1;
    }
    const size_t mask = index.size() - 1;
    for(size_t h = keyHash(key) & mask;; h = (h + 1) & mask)
    {
        const int32_t n = index[h];
        if(n < 0)
        {
            return -1;
        }
        if(keyEq(nodes[static_cast<size_t>(n)].key, key))
        {
            return n;
        }
    }
}

Value Table::getInt(int64_t k) const
{
    if(k >= 1 && static_cast<uint64_t>(k) <= arr.size())
    {
        return arr[static_cast<size_t>(k - 1)];
    }
    const int64_t n = findNode(Value::integer(k));
    return n < 0 ? Value() : nodes[static_cast<size_t>(n)].val;
}

Value Table::getStr(const Str* k) const
{
    const int64_t n = findNode(Value::object(const_cast<Str*>(k)));
    return n < 0 ? Value() : nodes[static_cast<size_t>(n)].val;
}

Value Table::get(const Value& key) const
{
    switch(key.tag())
    {
    case Tag::NIL:
        return {};
    case Tag::INT:
        return getInt(key.i());
    case Tag::FLOAT:
    {
        int64_t i = 0;
        if(floatToInt(key.n(), i, F2I::EXACT))
        {
            return getInt(i);
        }
        break;
    }
    default:
        break;
    }
    const int64_t n = findNode(key);
    return n < 0 ? Value() : nodes[static_cast<size_t>(n)].val;
}

void Table::rehash(size_t want)
{
    // drop the nodes cleared since the last rehash, then index the rest
    SVec<Node> kept{StateAlloc<Node>(st)};
    kept.reserve(want);
    for(Node& n : nodes)
    {
        if(!n.val.isNil())
        {
            kept.push_back(std::move(n));
        }
    }
    nodes.swap(kept);
    size_t cap = 8;
    while(cap < 2 * want)
    {
        cap *= 2;
    }
    index.assign(cap, -1);
    const size_t mask = cap - 1;
    for(size_t i = 0; i < nodes.size(); ++i)
    {
        size_t h = keyHash(nodes[i].key) & mask;
        while(index[h] >= 0)
        {
            h = (h + 1) & mask;
        }
        index[h] = static_cast<int32_t>(i);
    }
    liveNodes = nodes.size();
}

void Table::migrate()
{
    while(liveNodes > 0)
    {
        const int64_t n = findNode(Value::integer(static_cast<int64_t>(arr.size()) + 1));
        if(n < 0 || nodes[static_cast<size_t>(n)].val.isNil())
        {
            return;
        }
        arr.push_back(std::move(nodes[static_cast<size_t>(n)].val));
        nodes[static_cast<size_t>(n)].val = Value();
        --liveNodes;
    }
}

void Table::set(const Value& rawKey, Value val)
{
    const Value key = normKey(rawKey);
    if(key.isInt())
    {
        const int64_t k = key.i();
        if(k >= 1 && static_cast<uint64_t>(k) <= arr.size())
        {
            arr[static_cast<size_t>(k - 1)] = std::move(val);
            return;
        }
        if(k >= 1 && static_cast<uint64_t>(k) == arr.size() + 1 && !val.isNil())
        {
            const int64_t n = findNode(key);
            if(n >= 0 && !nodes[static_cast<size_t>(n)].val.isNil())
            {
                nodes[static_cast<size_t>(n)].val = Value(); // the key moves to the array part
                --liveNodes;
            }
            arr.push_back(std::move(val));
            migrate();
            return;
        }
    }
    const int64_t n = findNode(key);
    if(n >= 0)
    {
        Node& node = nodes[static_cast<size_t>(n)];
        if(node.val.isNil() && !val.isNil())
        {
            ++liveNodes;
        }
        else if(!node.val.isNil() && val.isNil())
        {
            --liveNodes;
        }
        node.val = std::move(val);
        return;
    }
    if(val.isNil())
    {
        return;
    }
    if(2 * (nodes.size() + 1) > index.size())
    {
        rehash(liveNodes + 1);
    }
    nodes.push_back(Node{.key = key, .val = std::move(val)});
    ++liveNodes;
    const size_t mask = index.size() - 1;
    size_t h = keyHash(key) & mask;
    while(index[h] >= 0)
    {
        h = (h + 1) & mask;
    }
    index[h] = static_cast<int32_t>(nodes.size() - 1);
}

int64_t Table::border() const
{
    const size_t n = arr.size();
    if(n > 0 && arr[n - 1].isNil())
    {
        if(n >= 2 && !arr[n - 2].isNil())
        {
            return static_cast<int64_t>(n - 1);
        }
        size_t i = 0;
        size_t j = n;
        while(j - i > 1)
        {
            const size_t m = (i + j) / 2;
            if(arr[m - 1].isNil())
            {
                j = m;
            }
            else
            {
                i = m;
            }
        }
        return static_cast<int64_t>(i);
    }
    // the array part is empty or ends in a value: sequence keys past it are absent (see migrate)
    return static_cast<int64_t>(n);
}

bool Table::next(const Value& key, Value& k, Value& v) const
{
    size_t ai = 0;
    size_t ni = 0;
    const Value nk = normKey(key);
    if(nk.isNil())
    {
        ai = 0;
    }
    else if(nk.isInt() && nk.i() >= 1 && static_cast<uint64_t>(nk.i()) <= arr.size())
    {
        ai = static_cast<size_t>(nk.i());
    }
    else
    {
        ai = arr.size();
        const int64_t n = findNode(nk);
        if(n < 0)
        {
            throw LangError{-1}; // the caller raises "invalid key to 'next'"
        }
        ni = static_cast<size_t>(n) + 1;
    }
    for(; ai < arr.size(); ++ai)
    {
        if(!arr[ai].isNil())
        {
            k = Value::integer(static_cast<int64_t>(ai) + 1);
            v = arr[ai];
            return true;
        }
    }
    for(; ni < nodes.size(); ++ni)
    {
        if(!nodes[ni].val.isNil())
        {
            k = nodes[ni].key;
            v = nodes[ni].val;
            return true;
        }
    }
    return false;
}

} // namespace jitkc::jkl
