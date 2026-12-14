// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <nanobind/stl/optional.h>

#include <roc/hostnumerics/block_dequantization.hpp>
#include <roc/hostnumerics/mx.hpp>

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace roc::hostnumerics::python_bindings {
void registerMxBindings(nb::module_& module) {
    module.def("dequantize_blocks", &dequantizeBlocks, "data"_a, "scales"_a, "block_axis"_a,
               "block_size"_a, "output_type"_a, "zero_points"_a = nb::none(),
               R"doc(
Decode a matrix of integer or floating-point codes of at most eight bits.
The scale shape matches the data shape except on block_axis, where the extent
is ceil(data_extent / block_size). Scales are floating-point values of at most
32 bits. Optional zero_points must have exactly the same ScalarType as data
and a shape broadcastable to scales.shape.

Compute (code - zero_point) * scale in Float32 and store the result as Float16,
BFloat16 or Float32 with the first dimension fastest, so a result with r rows
has strides [1, r]. The default zero point is 0. Invalid metadata raises
RuntimeError.

UInt4 data [[0, 7, 15]] with block_axis=1 and block_size=2 uses a scale shape
of [1, ceil(3 / 2)] = [1, 2]. Scales [[2, 0.5]] and a UInt4 zero point of 8
give [[-16, -2, 3.5]].
)doc");

    nb::class_<MxTensor>(module, "MxTensor", R"doc(
A rank-two block-scaled operand: packed data, its natural block scales, and the
block axis and size that associate them.

For a data coordinate (row, column), the scale coordinate is
(column, row // block_size) when block_axis is 0, or
(column // block_size, row) when block_axis is 1. A partial final block has
its own scale. test_mx_storage.py fills an allocation independently.
)doc")
        .def_static("allocate", &MxTensor::allocate, "shape"_a, "data_type"_a, "scale_type"_a,
                    "leading_dimension"_a, "block_axis"_a, "block_size"_a,
                    R"doc(
Allocate data with strides [1, leading_dimension], including padding through
its final column, and scales. Both start as zero bits. Data and E4M3, E5M3 and
E8M0Zero scales decode them as zero; E8M0 decodes a zero byte as 2^-127, its
smallest scale. A leading_dimension of None uses the row count. Data types
Float4E2M1, Float6E2M3, Float6E3M2, Float8E4M3 and Float8E5M2 accept E8M0 or
E8M0Zero scales; Float4E2M1 also accepts E4M3 or E5M3. Invalid ranks, axes,
block sizes, leading dimensions, type pairs and storage-size overflow raise
RuntimeError.
)doc")
        .def_ro("data", &MxTensor::data)
        .def_ro("scales", &MxTensor::scales)
        .def_ro("block_axis", &MxTensor::blockAxis)
        .def_ro("block_size", &MxTensor::blockSize);
}
}  // namespace roc::hostnumerics::python_bindings
