// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// hipblaslt_ext's solution-index API, one-for-one, as hipblaslt._core.ext: list every solution
// for a problem type, fetch them by catalog index, read a solution's index and SolutionUID, and
// check that one supports a problem. The name lookups aren't bound: a solution is identified by
// its UID.
#include "descriptors.hpp"
#include "init.hpp"
#include "matmul.hpp"
#include "status.hpp"

#include <hipblaslt/hipblaslt-ext.hpp>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace nb = nanobind;
using namespace hipblaslt_py;

namespace
{
    std::vector<HeuristicResult> listed(Handle&                                              handle,
                                        const std::vector<hipblasLtMatmulHeuristicResult_t>& raw)
    {
        std::vector<HeuristicResult> out;
        out.reserve(raw.size());
        for(const auto& r : raw)
            out.push_back(to_result(handle, r, std::nullopt));
        return out;
    }

    std::vector<HeuristicResult> get_all_algos(Handle&                 handle,
                                               hipblaslt_ext::GemmType gemm_type,
                                               hipblasOperation_t      op_a,
                                               hipblasOperation_t      op_b,
                                               hipDataType             type_a,
                                               hipDataType             type_b,
                                               hipDataType             type_c,
                                               hipDataType             type_d,
                                               hipblasComputeType_t    compute_type)
    {
        std::vector<hipblasLtMatmulHeuristicResult_t> raw;
        HIPBLASLT_CHECK(hipblaslt_ext::getAllAlgos(handle.raw(),
                                                   gemm_type,
                                                   op_a,
                                                   op_b,
                                                   type_a,
                                                   type_b,
                                                   type_c,
                                                   type_d,
                                                   compute_type,
                                                   raw));
        return listed(handle, raw);
    }

    std::vector<HeuristicResult> get_algos_from_index(Handle& handle, std::vector<int> indices)
    {
        std::vector<hipblasLtMatmulHeuristicResult_t> raw;
        HIPBLASLT_CHECK(hipblaslt_ext::getAlgosFromIndex(handle.raw(), indices, raw));
        return listed(handle, raw);
    }

    int get_index_from_algo(Algo& algo)
    {
        int index = hipblaslt_ext::getIndexFromAlgo(algo.algo);
        if(index < 0)
            throw nb::value_error("get_index_from_algo: this Algo has no catalog index");
        return index;
    }

    uint64_t get_uid_from_algo(Handle& handle, const Algo& algo)
    {
        return hipblaslt_ext::getUidFromAlgo(handle.raw(), algo.algo);
    }

    // The workspace `algo` needs for the problem, or None if it doesn't support it. The header
    // says the call may update the algo, so it gets the Algo itself, not a copy, and the answer
    // is recorded on it.
    std::optional<size_t> matmul_is_algo_supported(Handle&       handle,
                                                   MatmulDesc&   desc,
                                                   nb::handle    alpha,
                                                   MatrixLayout& a,
                                                   MatrixLayout& b,
                                                   nb::handle    beta,
                                                   MatrixLayout& c,
                                                   MatrixLayout& d,
                                                   Algo&         algo)
    {
        const char* caller = "matmul_is_algo_supported";
        // Any answer from an earlier problem stops applying, whatever happens here.
        algo.checked_workspace.reset();
        // Convert alpha and beta before checking descriptor and layouts: conversion can run Python
        // code (__float__, __index__) that mutates them.
        check_scale_type(desc, caller);
        Scalar alpha_s = scalar(alpha, desc.scale_type(), "alpha", caller);
        Scalar beta_s  = scalar(beta, desc.scale_type(), "beta", caller);
        // Another thread can't change the descriptor or layouts between the checks and the call.
        auto held = lock_all({&desc.mutex(), &a.mutex(), &b.mutex(), &c.mutex(), &d.mutex()});
        check_pointer_mode(desc, caller);
        check_layout(a, "A", caller);
        check_layout(b, "B", caller);
        check_layout(c, "C", caller);
        check_layout(d, "D", caller, true);
        check_dimensions(desc, a, b, c, d, caller);
        check_aux_stride(desc, d, caller);
        size_t workspace = 0;
        auto   status    = hipblaslt_ext::matmulIsAlgoSupported(handle.raw(),
                                                           desc.raw(),
                                                           alpha_s.ptr(),
                                                           a.raw(),
                                                           b.raw(),
                                                           beta_s.ptr(),
                                                           c.raw(),
                                                           d.raw(),
                                                           algo.algo,
                                                           workspace);
        if(status == HIPBLAS_STATUS_INVALID_VALUE)
            return std::nullopt;
        check_status(status, "hipblaslt_ext::matmulIsAlgoSupported");
        algo.checked_workspace = workspace;
        return workspace;
    }
} // namespace

void init_ext(nb::module_& m)
{
    auto ext = m.def_submodule(
        "ext",
        "hipblaslt-ext.hpp's solution-index API, one-for-one. Solutions are identified by "
        "solution_uid; a solution_index is good only within one library build.");

    ext.def("get_all_algos",
            &get_all_algos,
            nb::arg("handle"),
            nb::arg("gemm_type"),
            nb::arg("op_a"),
            nb::arg("op_b"),
            nb::arg("type_a"),
            nb::arg("type_b"),
            nb::arg("type_c"),
            nb::arg("type_d"),
            nb::arg("compute_type"),
            "Every solution for a problem type (not a size). Check one with "
            "matmul_is_algo_supported() before running it.");
    ext.def("get_algos_from_index",
            &get_algos_from_index,
            nb::arg("handle"),
            nb::arg("indices"),
            "The solutions at these catalog indices. Indices are good only within one library "
            "build.");
    ext.def("get_index_from_algo",
            &get_index_from_algo,
            nb::arg("algo"),
            "The solution's catalog index. Raises ValueError if it has none.");
    ext.def("get_uid_from_algo",
            &get_uid_from_algo,
            nb::arg("handle"),
            nb::arg("algo"),
            "The solution's SolutionUID, or 0 if it has none.");
    ext.def("matmul_is_algo_supported",
            &matmul_is_algo_supported,
            nb::arg("handle"),
            nb::arg("desc"),
            nb::arg("alpha"),
            nb::arg("a_layout"),
            nb::arg("b_layout"),
            nb::arg("beta"),
            nb::arg("c_layout"),
            nb::arg("d_layout"),
            nb::arg("algo"),
            "Bytes of workspace the solution needs for this problem, or None if it doesn't "
            "support it. Updates algo in place, as hipBLASLt may, and records the answer on it as "
            "checked_workspace. matmul() checks again against its own problem.");
}
