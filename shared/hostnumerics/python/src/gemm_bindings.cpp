// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <nanobind/stl/complex.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <complex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <roc/hostnumerics/gemm.hpp>
#include <roc/hostnumerics/permutation.hpp>

#include "bindings.hpp"
#include "selected_indices.hpp"
namespace nb = nanobind;
using namespace nb::literals;

namespace roc::hostnumerics::python_bindings {
namespace {
void validatePythonGemmBackend(GemmBackend backend) {
    if (backend == GemmBackend::Blas)
        throw std::runtime_error("Python reference_gemm exposes the Blocked backend.");
}

Tensor matmulOwned(Tensor a, Tensor b, ScalarType outputType, MatmulOptions options,
                   std::optional<Layout> outputLayout, GemmBackend backend) {
    validatePythonGemmBackend(backend);
    return matmul(std::move(a), std::move(b), outputType, options, std::move(outputLayout),
                  backend);
}

template <typename Order>
void matmulIntoBound(Tensor a, Tensor b, Tensor output, MatmulOptions options,
                     const SelectedIndices& indices, const Order& order, GemmBackend backend) {
    validatePythonGemmBackend(backend);
    withSelectedIndices(indices, [&](const auto& selected) {
        matmulInto(a, b, std::move(output), options, selected, order, backend);
    });
}

}  // namespace

void registerGemmBindings(nb::module_& module) {
    nb::class_<MatmulBlockScale>(
        module, "MatmulBlockScale",
        "For a row of A or column of B at coordinate f, use scales[f // free_block_size, "
        "k // block_size]. A final tile on either axis can be partial.")
        .def(nb::init<Tensor, size_t, size_t>(), "scales"_a, "block_size"_a,
             "free_block_size"_a = 1)
        .def_rw("scales", &MatmulBlockScale::scales)
        .def_rw("block_size", &MatmulBlockScale::blockSize)
        .def_rw("free_block_size", &MatmulBlockScale::freeBlockSize);

    nb::class_<MatmulOptions>(module, "_MatmulOptions")
        .def(nb::init<ScalarType>(), "accumulator_type"_a)
        .def_rw("accumulator_type", &MatmulOptions::accumulatorType)
        .def_rw("accumulation_rounding", &MatmulOptions::accumulationRounding)
        .def_rw("math_mode", &MatmulOptions::mathMode)
        .def_rw("compute_type_a", &MatmulOptions::computeTypeA)
        .def_rw("compute_type_b", &MatmulOptions::computeTypeB)
        .def_rw("pre_quantization_scales_a", &MatmulOptions::preQuantizationScalesA)
        .def_rw("pre_quantization_scales_b", &MatmulOptions::preQuantizationScalesB)
        .def_rw("block_scale_a", &MatmulOptions::blockScaleA)
        .def_rw("block_scale_b", &MatmulOptions::blockScaleB)
        .def_rw("conjugate_a", &MatmulOptions::conjugateA)
        .def_rw("conjugate_b", &MatmulOptions::conjugateB);

    module.def("_matmul", &matmulOwned, "a"_a, "b"_a, "output_type"_a, "options"_a,
               "output_layout"_a, "backend"_a);
    module.def(
        "_matmul_into",
        [](const Tensor& a, const Tensor& b, Tensor output, const MatmulOptions& options,
           GemmBackend backend) {
            validatePythonGemmBackend(backend);
            matmulInto(a, b, std::move(output), options, backend);
        },
        "a"_a, "b"_a, "output"_a, "options"_a, "backend"_a);
    module.def("_matmul_into", &matmulIntoBound<Permutation>, "a"_a, "b"_a, "output"_a, "options"_a,
               "indices"_a, "index_order"_a, "backend"_a);
    module.def("_matmul_into", &matmulIntoBound<LastDimensionFastest>, "a"_a, "b"_a, "output"_a,
               "options"_a, "indices"_a, "index_order"_a, "backend"_a);
}
}  // namespace roc::hostnumerics::python_bindings
