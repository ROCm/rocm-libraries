// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <span>

#include <roc/hostnumerics/scalar_type.hpp>
#include <roc/hostnumerics/shape.hpp>
#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics {
// Tiles a logical shape of equal rank with a private snapshot of an encoded
// seed tensor. Logical coordinate i holds seed[i[d] % seed.shape()[d]] in every
// dimension d, so the last tile along an axis may be partial. For example, the
// seed
//
//   [[1, 2],
//    [3, 4]]
//
// tiles the logical shape {4, 5} as
//
//   [[1, 2, 1, 2, 1],
//    [3, 4, 3, 4, 3],
//    [1, 2, 1, 2, 1],
//    [3, 4, 3, 4, 3]]
//
// The logical tensor is never stored; fillInto writes any region of it. The
// seed must have positive periods when the logical shape is nonempty. An empty
// logical shape stores a zero-initialized tile of the same shape and type as
// the seed.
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

    // Writes the region of the logical tensor that starts at logicalOrigin and
    // has the destination's shape. With the example seed and logical shape
    // {4, 5} above:
    //
    //   destination shape  logicalOrigin  destination values
    //   {4, 5}             {0, 0}         the whole logical tensor
    //   {2, 2}             {1, 1}         [[4, 3], [2, 1]]
    //   {1, 4}             {3, 1}         [[4, 3, 4, 3]]
    //   {3, 1}             {1, 4}         [[3], [1], [3]]
    //   {2, 2}             {3, 0}         throws; row 4 is outside {4, 5}
    //
    // The destination must match the seed's type and rank and have provably
    // distinct element offsets. Layout gaps and unaddressed packed bits are
    // preserved. The single-argument overload starts at the zero origin.
    void fillInto(Tensor destination, std::span<const size_t> logicalOrigin) const;
    void fillInto(Tensor destination) const;

   private:
    Tensor m_seed;
    Shape m_shape;
};
}  // namespace roc::hostnumerics
