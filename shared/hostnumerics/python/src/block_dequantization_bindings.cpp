// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <nanobind/stl/optional.h>

#include <roc/hostnumerics/block_dequantization.hpp>

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace roc::hostnumerics::python_bindings {
void registerBlockDequantizationBindings(nb::module_& module) {
    module.def("dequantize_blocks", &dequantizeBlocks, "data"_a, "scales"_a, "block_axis"_a,
               "block_size"_a, "output_type"_a, "zero_points"_a = nb::none(),
               R"doc(
Decode a matrix of integer or floating-point codes of at most eight bits.
The scale shape matches the data shape except on block_axis, where the extent
is ceil(data_extent / block_size). Scales are floating-point values of at most
32 bits. Optional zero_points must have exactly the same ScalarType as data
and a shape broadcastable to scales.shape. MxTensor.scales orders its axes as
(column, row), transposed relative to this function; pass
mx.scales.permute(Permutation([1, 0])) when decoding an MxTensor.

Compute (code - zero_point) * scale in Float32 and store the result as Float16,
BFloat16 or Float32 with the first dimension fastest, so a result with r rows
has strides [1, r]. The default zero point is 0. Metadata rejected by the
decoder (rank, axis, zero block size, types or shapes) raises RuntimeError;
negative block_axis or block_size values raise TypeError.

UInt4 data [[0, 7, 15]] with block_axis=1 and block_size=2 uses a scale shape
of [1, ceil(3 / 2)] = [1, 2]. Scales [[2, 0.5]] and a UInt4 zero point of 8
give [[-16, -2, 3.5]].
)doc");
}
}  // namespace roc::hostnumerics::python_bindings
