// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <roc/hostnumerics/tensor.hpp>
#include <span>

namespace roc::hostnumerics {
// Repeats a private snapshot of an encoded seed tensor across a logical shape
// of equal rank. Each logical coordinate i reads seed[i[d] % seed.shape()[d]]
// in every dimension. For example, [10, 20, 30] repeated across six elements
// gives [10, 20, 30, 10, 20, 30]. A two-element region at origin 2 gives
// [30, 10]. The seed must have positive periods when the logical shape is
// nonempty. An empty logical shape stores a zero-initialized tile of the same
// shape and type as the seed.
//
// Copies share the immutable snapshot.
// See the tutorial in tests/periodic_initialization_test.cpp.
class PeriodicInitialization {
   public:
    PeriodicInitialization(const Tensor& seedTile, Shape logicalShape);

    ScalarType type() const;
    const Shape& shape() const;
    const Shape& periods() const;
    size_t seedStorageBytes() const;

    // An independent compact copy for computing a reference from stored values.
    Tensor copySeedTile() const;

    // The destination's shape specifies a region starting at logicalOrigin.
    // The entire region must fit, with matching type and rank and provably
    // distinct destination offsets. Layout gaps and unaddressed packed bits
    // are preserved. The single-argument overload starts at the zero origin.
    void fillInto(Tensor destination, std::span<const size_t> logicalOrigin) const;
    void fillInto(Tensor destination) const;

   private:
    Tensor m_seed;
    Shape m_shape;
};
}  // namespace roc::hostnumerics
