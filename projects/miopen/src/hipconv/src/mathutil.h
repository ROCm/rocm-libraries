#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

// builtin max is not constexpr, so we define our own. These are plain constexpr
// (no __device__ __host__): HIP treats constexpr functions as host+device, and
// dropping the qualifiers lets the non-HIP mathutil_test compile under a plain
// C++ compiler.
//
// The same host+device treatment is why <bit> and <numeric> are not used here.
// MSVC implements std::countr_zero with runtime ISA dispatch through the host
// global __isa_available, and std::gcd on top of it, so a device call to either
// fails to compile on Windows. See docs/windows-device-compilation.md. Where a
// replacement uses a clang builtin it carries a plain-C++ fallback, because
// mathutil_test builds as CXX and need not be compiled by clang.
inline constexpr int maximum(int a, int b)
{
    return (a > b) ? a : b;
}

inline constexpr int minimum(int a, int b)
{
    return (a < b) ? a : b;
}

// Overflow contract of divup<Policy>(x, y), for y > 0.
enum class DivupPolicy
{
    // (x + y - 1) / y, for x >= 0. Overflows when x is within y - 1 of T's maximum.
    may_overflow,
    // 1 + (x - 1) / y, for x > 0. At x == 0 it returns 1 for a signed T, and T's maximum / y + 1
    // for an unsigned T.
    assume_positive,
    // x / y + (x % y != 0), for x >= 0. Never overflows; one multiply-subtract more than
    // may_overflow.
    no_overflow,
    // 0 for x <= 0, else 1 + (x - 1) / y. Never overflows. A branch skips the division when x is
    // uniform across the wave; with divergent x it adds a branch to no_overflow's cost.
    no_overflow_uniform,
};

template <DivupPolicy Policy = DivupPolicy::may_overflow, std::integral T>
constexpr T divup(T x, T y)
{
    if constexpr(Policy == DivupPolicy::may_overflow)
        return (x + y - 1) / y;
    else if constexpr(Policy == DivupPolicy::assume_positive)
        return 1 + (x - 1) / y;
    else if constexpr(Policy == DivupPolicy::no_overflow)
        return x / y + (x % y != 0);
    else
        return x > 0 ? 1 + (x - 1) / y : 0;
}

// Return the least multiple of divisor greater than or equal to x.
inline constexpr int32_t make_divisible(int32_t x, int32_t divisor)
{
    return divup(x, divisor) * divisor;
}

// Return the least multiple of divisor greater than or equal to x.
inline constexpr int64_t make_divisible(int64_t x, int64_t divisor)
{
    return divup(x, divisor) * divisor;
}

inline constexpr size_t make_divisible(size_t x, size_t divisor)
{
    return divup(x, divisor) * divisor;
}

// Greatest common divisor of two non-negative values.
inline constexpr int gcd(int a, int b)
{
    while(b != 0)
    {
        const int remainder = a % b;
        a                   = b;
        b                   = remainder;
    }
    return a;
}

// Least common multiple of two non-negative values.
//
// Zero when either argument is zero, as std::lcm is, which also keeps gcd's zero out of
// the divisor. Divides before multiplying so the intermediate cannot overflow where the
// result itself fits.
inline constexpr int lcm(int a, int b)
{
    if(a == 0 || b == 0)
        return 0;
    return (a / gcd(a, b)) * b;
}

// Replacements for std::countr_zero and std::popcount, which device-reachable
// code must not call: MSVC routes <bit> through the host global
// __isa_available. Each builtin carries a plain-C++ fallback, as split_pow2
// does and for the same reason.
//
// For a power of two n, count_trailing_zeros(n) == ilog2(n), but on a runtime
// value ilog2's loop stays a loop where count_trailing_zeros is one s_ctz.
inline constexpr int count_trailing_zeros(uint32_t n)
{
    // std::countr_zero(0) is the width; __builtin_ctz(0) is undefined and the
    // fallback scan would not terminate.
    if(n == 0)
        return 32;
#if defined(__clang__) || defined(__GNUC__)
    return __builtin_ctz(n);
#else
    int k = 0;
    while(((n >> k) & 1u) == 0u)
        ++k;
    return k;
#endif
}

inline constexpr int popcount(uint32_t n)
{
#if defined(__clang__) || defined(__GNUC__)
    return __builtin_popcount(n);
#else
    // Kernighan: each step clears the lowest set bit.
    int k = 0;
    for(; n != 0; n &= n - 1)
        ++k;
    return k;
#endif
}

// is_power_of_two and ilog2 are bunnies' own, which bunnies.hpp exports from
// here, so that host-only code such as block_fold.hpp and its test, which
// cannot include bunnies.hpp, shares them with the kernels.
template <std::integral T>
constexpr auto is_power_of_two(T x) -> bool
{
    return x > 0 && ((x & (x - 1)) == 0);
}

// floor(log2(x)) for x >= 1, and 0 for x < 1. A __builtin_clz path would give
// a runtime x one instruction, but it changes the register allocation of
// kernels that call ilog2 today (SGPR spills in depthwise_1d_toeplitz), so it
// stays the loop; count_trailing_zeros serves a runtime power of two.
template <std::integral T>
constexpr auto ilog2(T x) -> T
{
    T l = 0;
    while(x > 1)
    {
        ++l;
        x >>= 1;
    }
    return l;
}

// Factor n = pow2 * odd, where pow2 is the largest power of two dividing n.
//
// Requires n > 0. Used to size the direct_l1 K-partition: the power-of-two
// factor of the K-block count decides how evenly the blocks split across the
// power-of-two XCD count.
struct SplitPow2
{
    uint32_t pow2;
    uint32_t odd;
};

inline constexpr SplitPow2 split_pow2(uint32_t n)
{
    // n == 0 has no largest-power-of-two factor, so report the trivial factoring 1 * 0.
    // __builtin_ctz(0) is undefined and the fallback scan would not terminate either.
    if(n == 0)
        return {1, 0};
#if defined(__clang__) || defined(__GNUC__)
    const int k = __builtin_ctz(n);
#else
    // Portable fallback for mathutil_test under a compiler without the builtin. Clang
    // recognises this idiom at only a few of the call sites, so it is a fallback rather
    // than the implementation.
    int k = 0;
    while(((n >> k) & 1u) == 0u)
        ++k;
#endif
    return {uint32_t(1) << k, n >> k};
}

// Let
//
// idx = \sum_{i=0}^{N-1} j[i] \prod_{k=i+1}^{N-1} shape[k]
//
// That is, idx is the canonical linear index of a tensor in row-major format.
// This function returns the coordinate tuple j given a linear index idx.
template <std::size_t N, typename T>
constexpr auto linear_index_to_coord(T idx, std::array<T, N> const& shape) -> std::array<T, N>
{
    std::array<T, N> j;
    for(std::size_t i = N - 1; i >= 1; --i)
    {
        T idx_div = idx / shape[i];
        j[i]      = idx - idx_div * shape[i];
        idx       = idx_div;
    }
    j[0] = idx;
    return j;
}

// Must ensure that b >= 1
template <std::integral T>
constexpr auto mod(T a, T b) -> T
{
    if constexpr(std::is_unsigned_v<T>)
    {
        return a % b;
    }
    else
    {
        T r = a % b;
        return r < 0 ? r + b : r;
    }
}

// Floor and ceiling of a / b, for b > 0 and a of either sign.
//
// divup<Policy> rounds a non-negative a up; ceil_div also takes a negative a.
template <std::integral T>
constexpr auto floor_div(T a, T b) -> T
{
    return a / b - (a % b != 0 && a < 0);
}

template <std::integral T>
constexpr auto ceil_div(T a, T b) -> T
{
    return -floor_div(-a, b);
}

// Length of [lo, lo + len) inside [0, n).
template <std::integral T>
constexpr auto overlap(T lo, T len, T n) -> T
{
    const T a = lo > 0 ? lo : T{0};
    const T b = lo + len < n ? lo + len : n;
    return b > a ? b - a : T{0};
}

// Integers u in [0, n) with lo <= u × step <= hi, for step > 0.
constexpr int multiples_in(int lo, int hi, int step, int n)
{
    return maximum(0, minimum(n, floor_div(hi, step) + 1) - maximum(0, ceil_div(lo, step)));
}

// Inputs in [0, in) read by the tiles of `tile` outputs that cover [0, out), summed over the tiles.
//
// The tile at output t reads tile + k - 1 inputs from t - pad.
constexpr int64_t tiled_window_inputs(int out, int tile, int k, int pad, int in)
{
    int64_t sum = 0;
    for(int t = 0; t < out; t += tile)
        sum += overlap(t - pad, tile + k - 1, in);
    return sum;
}
