// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include <roc/hostnumerics/axis_reduction.hpp>

#include "detail/index_iteration.hpp"
#include "detail/prepared_scalar_storage.hpp"
#include "detail/reduction_slices.hpp"

namespace roc::hostnumerics {
namespace {
enum class Operation { Sum, Mean, Maximum };

// Adds doubles without rounding. Finite magnitudes accumulate in one integer per
// sign, counting units of 2^-1074, the smallest subnormal double. Doubles are
// below 2^1024, so 34 words hold the sum of 2^64 magnitudes.
class ExactSum {
   public:
    void add(double value) {
        const auto bits = std::bit_cast<uint64_t>(value);
        const bool negative = bits >> 63 != 0;
        const auto exponent = static_cast<unsigned>(bits >> 52 & 0x7ff);
        uint64_t significand = bits & ((uint64_t{1} << 52) - 1);
        if (exponent == 0x7ff) {
            if (significand != 0)
                m_nan = true;
            else
                (negative ? m_negativeInfinity : m_positiveInfinity) = true;
            return;
        }
        // The value is the significand in units of 2^-1074, shifted left this far.
        unsigned position = 0;
        if (exponent != 0) {
            significand |= uint64_t{1} << 52;
            position = exponent - 1;
        }
        const unsigned word = position / 64;
        const unsigned shift = position % 64;
        const uint64_t low = significand << shift;
        const uint64_t high = shift == 0 ? 0 : significand >> (64 - shift);
        Words& words = negative ? m_negative : m_positive;
        words[word] += low;
        uint64_t carry = words[word] < low;
        words[word + 1] += carry;
        carry = words[word + 1] < carry;
        words[word + 1] += high;
        carry |= words[word + 1] < high;
        for (size_t i = word + 2; carry != 0; ++i) carry = ++words[i] == 0;
    }

    // Rounds the sum divided by count to the nearest T, with ties to even.
    template <typename T>
    T roundedQuotient(uint64_t count) const {
        if (m_nan || (m_positiveInfinity && m_negativeInfinity))
            return std::numeric_limits<T>::quiet_NaN();
        if (m_positiveInfinity) return std::numeric_limits<T>::infinity();
        if (m_negativeInfinity) return -std::numeric_limits<T>::infinity();
        const bool negative = std::lexicographical_compare(m_positive.rbegin(), m_positive.rend(),
                                                           m_negative.rbegin(), m_negative.rend());
        const Words magnitude =
            negative ? difference(m_negative, m_positive) : difference(m_positive, m_negative);
        int top = static_cast<int>(magnitude.size()) - 1;
        while (top >= 0 && magnitude[top] == 0) --top;
        if (top < 0) return T{0};
        top = top * 64 + 63 - std::countl_zero(magnitude[top]);

        // Divide one bit at a time from the leading bit. Keep T's precision, but no
        // bit below T's smallest subnormal. Round on the next quotient bit and on
        // whether anything nonzero remains below it.
        constexpr int precision = std::numeric_limits<T>::digits;
        constexpr int lowest = 1074 + std::numeric_limits<T>::min_exponent - precision;
        int roundPosition = lowest;
        bool leadingBitFound = false;
        uint64_t remainder = 0;
        uint64_t kept = 0;
        for (int position = top;; --position) {
            const bool carried = remainder >> 63 != 0;
            remainder = remainder << 1 | (position >= 0 && bitAt(magnitude, position));
            const bool quotientBit = carried || remainder >= count;
            if (quotientBit) remainder -= count;
            if (quotientBit && !leadingBitFound) {
                leadingBitFound = true;
                roundPosition = std::max(position - (precision - 1), lowest);
            }
            if (position >= roundPosition) {
                kept = kept << 1 | quotientBit;
                continue;
            }
            const bool sticky = remainder != 0 || anyBitBelow(magnitude, position);
            if (quotientBit && (sticky || (kept & 1) != 0)) ++kept;
            break;
        }
        const auto result =
            static_cast<T>(std::ldexp(static_cast<double>(kept), roundPosition - 1074));
        return negative ? -result : result;
    }

   private:
    using Words = std::array<uint64_t, 34>;

    // Requires larger >= smaller.
    static Words difference(const Words& larger, const Words& smaller) {
        Words result;
        uint64_t borrow = 0;
        for (size_t i = 0; i < result.size(); ++i) {
            result[i] = larger[i] - smaller[i] - borrow;
            borrow = larger[i] < smaller[i] || (larger[i] == smaller[i] && borrow != 0);
        }
        return result;
    }

    static bool bitAt(const Words& words, int position) {
        return (words[position / 64] >> (position % 64) & 1) != 0;
    }

    static bool anyBitBelow(const Words& words, int position) {
        if (position <= 0) return false;
        const int word = position / 64;
        for (int i = 0; i < word; ++i)
            if (words[i] != 0) return true;
        const int shift = position % 64;
        return shift != 0 && (words[word] & ((uint64_t{1} << shift) - 1)) != 0;
    }

    Words m_positive{};
    Words m_negative{};
    bool m_nan = false;
    bool m_positiveInfinity = false;
    bool m_negativeInfinity = false;
};

template <typename T>
Tensor reduce(const Tensor& input, size_t axis, bool keepDims, Operation op) {
    constexpr ScalarConversionOptions conversion{IntegerRounding::TowardZero,
                                                 IntegerOverflow::Identity};
    const detail::ReductionPlan plan(input.shape(), std::array{axis});
    const size_t count = input.shape()[axis];
    if (count == 0 && op != Operation::Sum)
        throw std::runtime_error("Mean and maximum require a nonempty axis.");
    Tensor result = Tensor::allocateUninitialized(input.type(), plan.outputShape);
    plan.forEachSlice([&](auto destination, auto visit) {
        const auto values = [&](auto consume) {
            visit([&](auto index) {
                consume(detail::preparedDecodeScalarKnown<detail::ScalarTag<nativeScalarType<T>>,
                                                          double>(
                    input.rawEncodedBackingStorage(),
                    detail::preparedElementOffset(input.layout(), index)));
            });
        };
        T value;
        if (op == Operation::Maximum) {
            double peak = -std::numeric_limits<double>::infinity();
            values([&](double x) {
                if (x > peak || std::isnan(x)) peak = x;
            });
            value = static_cast<T>(peak);
        } else {
            ExactSum total;
            values([&](double x) { total.add(x); });
            value = total.roundedQuotient<T>(op == Operation::Mean ? count : 1);
        }
        result.storeFrom(destination, value, conversion);
    });
    return keepDims ? result.expandDims(axis) : result;
}

Tensor reduce(const Tensor& input, size_t axis, bool keepDims, Operation op) {
    if (input.type() == ScalarType::Float32) return reduce<float>(input, axis, keepDims, op);
    if (input.type() == ScalarType::Float64) return reduce<double>(input, axis, keepDims, op);
    throw std::runtime_error("Axis reductions require Float32 or Float64 input.");
}
}  // namespace

Tensor sum(const Tensor& input, size_t axis, bool keepDims) {
    return reduce(input, axis, keepDims, Operation::Sum);
}
Tensor mean(const Tensor& input, size_t axis, bool keepDims) {
    return reduce(input, axis, keepDims, Operation::Mean);
}
Tensor maximum(const Tensor& input, size_t axis, bool keepDims) {
    return reduce(input, axis, keepDims, Operation::Maximum);
}
}  // namespace roc::hostnumerics
