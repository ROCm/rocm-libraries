#pragma once

// Dispatch keys and the compile-time tables that map a key to a family's configs.
//
// docs/config-ranking.md, "One loop builds the queue".

#include "hash.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <type_traits>
#include <utility>

namespace hipconv
{

struct ConvParams;

// The run of a key's configs in a table sorted by (key, table position).
struct KeyRun
{
    std::uint16_t first = 0;
    std::uint16_t count = 0;
};

// One slot of an open-addressing table of a family's distinct keys; empty where run.count is 0.
struct KeySlot
{
    std::uint32_t key = 0;
    KeyRun run;
};

// `order` holds the table positions sorted by (key, table position); `slots` is the
// open-addressing table of the keys' runs in `order`.
template <std::size_t N, std::size_t CAP>
struct KeyTable
{
    std::array<KeySlot, CAP> slots{};
    std::array<std::uint16_t, N> order{};
};

// The run of `key`, empty if no config has it.
//
// Linear probing from key mod the capacity; at most half the slots are filled, so the probe
// reaches an empty slot.
constexpr KeyRun find_key(std::span<const KeySlot> slots, std::uint32_t key)
{
    const std::size_t mask = slots.size() - 1;
    for(std::size_t i = key & mask;; i = (i + 1) & mask)
        if(slots[i].run.count == 0 || slots[i].key == key)
            return slots[i].run;
}

// The index of the slot holding `key`, or of the empty slot where it would go.
template <std::size_t CAP>
constexpr std::size_t probe_slot(const std::array<KeySlot, CAP>& slots, std::uint32_t key)
{
    for(std::size_t i = key & (CAP - 1);; i = (i + 1) & (CAP - 1))
        if(slots[i].run.count == 0 || slots[i].key == key)
            return i;
}

// The table capacity for `keys`: the power of two at least twice the number of distinct keys.
template <std::size_t N>
constexpr std::size_t key_capacity(const std::array<std::uint32_t, N>& keys)
{
    constexpr std::size_t CAP = std::bit_ceil(2 * (N > 0 ? N : 1));
    std::array<KeySlot, CAP> slots{};
    std::size_t distinct = 0;
    for(const std::uint32_t k : keys)
    {
        KeySlot& s = slots[probe_slot(slots, k)];
        if(s.run.count == 0)
        {
            s = {k, {0, 1}};
            ++distinct;
        }
    }
    return std::bit_ceil(2 * (distinct > 0 ? distinct : 1));
}

// The key table of `keys`, the dispatch keys of a family's configs in table order.
template <std::size_t CAP, std::size_t N>
constexpr KeyTable<N, CAP> make_key_table(const std::array<std::uint32_t, N>& keys)
{
    static_assert(N <= UINT16_MAX);
    KeyTable<N, CAP> t;
    for(const std::uint32_t k : keys)
    {
        KeySlot& s = t.slots[probe_slot(t.slots, k)];
        s.key      = k;
        ++s.run.count;
    }
    // Runs in order of each key's first config; `filled` counts the positions placed in each run.
    std::array<std::uint16_t, CAP> filled{};
    std::uint16_t next = 0;
    for(std::size_t i = 0; i < N; ++i)
    {
        const std::size_t s = probe_slot(t.slots, keys[i]);
        if(filled[s] == 0)
        {
            t.slots[s].run.first = next;
            next += t.slots[s].run.count;
        }
        t.order[t.slots[s].run.first + filled[s]++] = static_cast<std::uint16_t>(i);
    }
    return t;
}

// The key of a family that has no fields to key on: every config is a candidate for every layer.
struct NoKey
{
    constexpr bool operator==(const NoKey&) const = default;
};

// Converts from anything, so a function taking it is the worst viable match.
struct AnyArgument
{
    template <class T>
    constexpr AnyArgument(const T& /*arg*/)
    {
    }
};

// The keys of a family that defines no key_of and key_for.
//
// Both take AnyArgument, so a family's own key_of or key_for, found by ADL, beats these defaults
// in unqualified calls from any namespace, config_keys in namespace hipconv included.
constexpr NoKey key_of(AnyArgument /*cfg*/)
{
    return {};
}
constexpr NoKey key_for(AnyArgument /*par*/)
{
    return {};
}

// Converts to any scalar, so K{KeyField{}...} compiles for as many fields as K has.
struct KeyField
{
    template <class T>
    requires std::is_scalar_v<T> constexpr operator T() const;
};

template <class K, class... Fields>
constexpr std::size_t key_field_count()
{
    if constexpr(requires { K{Fields{}..., KeyField{}}; })
        return key_field_count<K, Fields..., KeyField>();
    else
        return sizeof...(Fields);
}

template <class T>
constexpr std::int32_t key_word(T v)
{
    if constexpr(std::is_enum_v<T>)
        return static_cast<std::int32_t>(static_cast<std::underlying_type_t<T>>(v));
    else
        return static_cast<std::int32_t>(v);
}

template <class... T>
constexpr std::uint32_t hash_key_words(const T&... v)
{
    return murmur3_32_words({key_word(v)...});
}

// The dispatch key: the hash of a key's fields in declaration order.
//
// A key is an aggregate of up to 10 scalar fields. A nested aggregate's fields would be counted
// one by one, and the structured binding below would then fail to compile.
template <class K>
constexpr std::uint32_t key_hash(const K& k)
{
    constexpr std::size_t n = key_field_count<K>();
    static_assert(n <= 10, "key_hash binds at most 10 fields");
    // clang-format off
    if constexpr(n == 0) return hash_key_words();
    else if constexpr(n == 1) { const auto& [a] = k; return hash_key_words(a); }
    else if constexpr(n == 2) { const auto& [a, b] = k; return hash_key_words(a, b); }
    else if constexpr(n == 3) { const auto& [a, b, c] = k; return hash_key_words(a, b, c); }
    else if constexpr(n == 4) { const auto& [a, b, c, d] = k; return hash_key_words(a, b, c, d); }
    else if constexpr(n == 5) { const auto& [a, b, c, d, e] = k; return hash_key_words(a, b, c, d, e); }
    else if constexpr(n == 6) { const auto& [a, b, c, d, e, f] = k; return hash_key_words(a, b, c, d, e, f); }
    else if constexpr(n == 7) { const auto& [a, b, c, d, e, f, g] = k; return hash_key_words(a, b, c, d, e, f, g); }
    else if constexpr(n == 8) { const auto& [a, b, c, d, e, f, g, h] = k; return hash_key_words(a, b, c, d, e, f, g, h); }
    else if constexpr(n == 9) { const auto& [a, b, c, d, e, f, g, h, i] = k; return hash_key_words(a, b, c, d, e, f, g, h, i); }
    else { const auto& [a, b, c, d, e, f, g, h, i, j] = k; return hash_key_words(a, b, c, d, e, f, g, h, i, j); }
    // clang-format on
}

// The dispatch key of each entry of the config table Configs, and the key table built from them.
template <const auto& Configs>
inline constexpr auto config_keys = [] {
    std::array<std::uint32_t, std::size(Configs)> k{};
    for(std::size_t i = 0; i < k.size(); ++i)
        k[i] = key_hash(key_of(Configs[i]));
    return k;
}();
template <const auto& Configs>
inline constexpr auto config_key_table =
    make_key_table<key_capacity(config_keys<Configs>)>(config_keys<Configs>);

// The key table and key function of a group of one kernel with no Key.
// Every layer has NoKey's hash.
inline constexpr auto single_kernel_keys = make_key_table<2>(std::array{key_hash(NoKey{})});
constexpr std::uint32_t no_key(const ConvParams& /*par*/)
{
    return key_hash(NoKey{});
}

} // namespace hipconv
