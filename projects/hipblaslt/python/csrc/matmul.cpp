// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// The heuristic query and the low-level matmul. Three quiet failures are checked here, before
// hipBLASLt sees the call:
//   - alpha and beta are passed in the descriptor's scale type, and the scale type must be the
//     one the compute type implies: hipBLASLt reads them through a void* at the compute type's
//     width, so any other scale type is read as the wrong number;
//   - the workspace must be at least as big as the chosen solution needs, and the size passed to
//     hipBLASLt is always the buffer's own;
//   - each operand must match its layout's data type and be big enough for the layout, with the
//     layout limited to what that size check understands (strided batches, COL or ROW order).
#include "matmul.hpp"
#include "descriptors.hpp"
#include "device_array.hpp"
#include "init.hpp"
#include "status.hpp"

#include <hipblaslt/hipblaslt-ext.hpp>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace nb = nanobind;
using namespace hipblaslt_py;

namespace hipblaslt_py
{
    // The scale type hipBLASLt reads alpha and beta as, for a compute type, or none if the
    // bindings don't know it.
    std::optional<hipDataType> scale_type_for(hipblasComputeType_t compute)
    {
        switch(compute)
        {
        case HIPBLAS_COMPUTE_16F:
            return HIP_R_16F;
        case HIPBLAS_COMPUTE_32F:
        case HIPBLAS_COMPUTE_32F_FAST_16F:
        case HIPBLAS_COMPUTE_32F_FAST_16BF:
        case HIPBLAS_COMPUTE_32F_FAST_TF32:
        case HIPBLAS_COMPUTE_32F_EMULATED_FIXEDPOINT:
            return HIP_R_32F;
        case HIPBLAS_COMPUTE_64F:
        case HIPBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT:
            return HIP_R_64F;
        case HIPBLAS_COMPUTE_32I:
            return HIP_R_32I;
        default:
            return std::nullopt;
        }
    }

    std::string name_of(nb::handle enum_value)
    {
        return nb::cast<std::string>(nb::str(enum_value));
    }

    void check_scale_type(const MatmulDesc& desc, const char* caller)
    {
        auto want = scale_type_for(desc.compute_type());
        if(want == HIP_R_16F)
            throw nb::value_error((std::string(caller) + ": compute type "
                                   + name_of(nb::cast(desc.compute_type()))
                                   + " isn't supported yet: it reads alpha and beta as float16")
                                      .c_str());
        if(!want)
            throw nb::value_error((std::string(caller) + ": compute type "
                                   + name_of(nb::cast(desc.compute_type()))
                                   + " isn't supported yet")
                                      .c_str());
        if(*want != desc.scale_type())
            throw nb::value_error(
                (std::string(caller) + ": hipBLASLt reads alpha and beta at the compute type's "
                 + "width, so " + name_of(nb::cast(desc.compute_type())) + " needs scale type "
                 + name_of(nb::cast(*want)) + ", not " + name_of(nb::cast(desc.scale_type())))
                    .c_str());
    }

    // A real Python number (an int, a float, or a NumPy integer or floating scalar) as a double.
    // Strings, bools (Python's or NumPy's) and complex numbers are refused.
    double number(nb::handle value, const std::string& what)
    {
        // numbers.Real covers NumPy's floating and integer scalars, but not its bool or complex
        // ones. ml_dtypes' scalars (bfloat16, the fp8 formats) are real but not registered.
        static nb::handle real = nb::object(nb::module_::import_("numbers").attr("Real")).release();
        PyObject*         o    = value.ptr();
        bool              index          = PyIndex_Check(o);
        auto              from_ml_dtypes = [](PyObject* o) {
            PyObject* mod
                = PyObject_GetAttrString(reinterpret_cast<PyObject*>(Py_TYPE(o)), "__module__");
            if(!mod)
            {
                PyErr_Clear();
                return false;
            }
            bool yes
                = PyUnicode_Check(mod) && PyUnicode_CompareWithASCIIString(mod, "ml_dtypes") == 0;
            Py_DECREF(mod);
            return yes;
        };
        if(PyBool_Check(o) || !(index || nb::isinstance(value, real) || from_ml_dtypes(o)))
            throw nb::type_error((what + " must be a real number").c_str());
        double v;
        if(index)
        {
            PyObject* i = PyNumber_Index(o);
            if(!i)
                throw nb::python_error();
            v = PyLong_AsDouble(i);
            Py_DECREF(i);
        }
        else
            v = PyFloat_AsDouble(o);
        if(v == -1.0 && PyErr_Occurred())
        {
            nb::python_error e;
            if(e.matches(PyExc_OverflowError))
                throw nb::value_error((what + " is too large").c_str());
            if(e.matches(PyExc_TypeError))
                nb::raise_from(e, PyExc_TypeError, "%s must be a real number", what.c_str());
            throw e;
        }
        return v;
    }

    HeuristicResult to_result(Handle&                                 handle,
                              const hipblasLtMatmulHeuristicResult_t& raw,
                              std::optional<int>                      heuristic_rank)
    {
        HeuristicResult hr;
        hr.algo.algo           = raw.algo;
        hr.algo.heuristic_rank = heuristic_rank;
        hr.algo.solution_index = hipblaslt_ext::getIndexFromAlgo(hr.algo.algo);
        hr.algo.solution_uid   = hipblaslt_ext::getUidFromAlgo(handle.raw(), hr.algo.algo);
        hr.workspace_size      = raw.workspaceSize;
        hr.waves_count         = raw.wavesCount;
        return hr;
    }

    Scalar scalar(nb::handle value, hipDataType scale_type, const char* name, const char* caller)
    {
        const std::string what = std::string(caller) + ": " + name;
        double            v    = number(value, what);
        Scalar            s{};
        switch(scale_type)
        {
        case HIP_R_32F:
            s.f32 = static_cast<float>(v);
            if((std::isfinite(v) && !std::isfinite(s.f32)) || (v != 0 && s.f32 == 0))
                throw nb::value_error((what + " doesn't fit in a float32").c_str());
            return s;
        case HIP_R_64F:
            s.f64 = v;
            return s;
        case HIP_R_32I:
        {
            if(v != std::floor(v) || v < std::numeric_limits<int32_t>::min()
               || v > std::numeric_limits<int32_t>::max())
                throw nb::value_error((what + " must be an int32 for an int32 scale type").c_str());
            s.i32 = static_cast<int32_t>(v);
            return s;
        }
        default:
            throw nb::value_error((std::string(caller) + ": scale type "
                                   + nb::cast<std::string>(nb::str(nb::cast(scale_type)))
                                   + " isn't supported yet; use R_32F, R_64F or R_32I")
                                      .c_str());
        }
    }
} // namespace hipblaslt_py

namespace
{
    // A UID as hipBLASLt writes it: "0u" and unpadded base62 digits.
    std::string format_uid(uint64_t uid)
    {
        static const char digits[]
            = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
        std::string out;
        do
        {
            out.insert(out.begin(), digits[uid % 62]);
            uid /= 62;
        } while(uid);
        return "0u" + out;
    }

    std::vector<HeuristicResult> heuristic(Handle&       handle,
                                           MatmulDesc&   desc,
                                           MatrixLayout& a,
                                           MatrixLayout& b,
                                           MatrixLayout& c,
                                           MatrixLayout& d,
                                           Preference&   pref,
                                           int           max_results)
    {
        if(max_results < 1)
            throw nb::value_error("heuristic: max_results must be at least 1");
        std::vector<hipblasLtMatmulHeuristicResult_t> raw(max_results);
        int                                           returned = 0;
        HIPBLASLT_CHECK(hipblasLtMatmulAlgoGetHeuristic(handle.raw(),
                                                        desc.raw(),
                                                        a.raw(),
                                                        b.raw(),
                                                        c.raw(),
                                                        d.raw(),
                                                        pref.raw(),
                                                        max_results,
                                                        raw.data(),
                                                        &returned));
        std::vector<HeuristicResult> out;
        int                          dropped = 0;
        for(int i = 0; i < returned; ++i)
        {
            if(raw[i].state != HIPBLAS_STATUS_SUCCESS)
            {
                ++dropped;
                continue;
            }
            out.push_back(to_result(handle, raw[i], static_cast<int>(out.size())));
        }
        if(dropped)
            nb::module_::import_("logging")
                .attr("getLogger")("hipblaslt")
                .attr("info")("heuristic: dropped %d of %d results whose state wasn't SUCCESS",
                              dropped,
                              returned);
        return out;
    }

    template <typename T>
    T layout_attr(const MatrixLayout& l, hipblasLtMatrixLayoutAttribute_t attr)
    {
        T      v{};
        size_t written = 0;
        HIPBLASLT_CHECK(hipblasLtMatrixLayoutGetAttribute(l.raw(), attr, &v, sizeof(v), &written));
        return v;
    }

    // The operand's type must be the layout's, and it must hold every element the layout reaches.
    void check_operand(const DeviceArray&  arr,
                       const MatrixLayout& l,
                       const char*         name,
                       bool                output = false)
    {
        auto type
            = static_cast<hipDataType>(layout_attr<uint32_t>(l, HIPBLASLT_MATRIX_LAYOUT_TYPE));
        if(arr.dtype() != type)
            throw nb::value_error((std::string("matmul: ") + name + " is a "
                                   + nb::cast<std::string>(nb::str(nb::cast(arr.dtype())))
                                   + " DeviceArray, but its layout is "
                                   + nb::cast<std::string>(nb::str(nb::cast(type))))
                                      .c_str());
        const std::string where = std::string("matmul: ") + name + "'s layout ";
        int32_t           mode  = layout_attr<int32_t>(l, HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE);
        if(mode != HIPBLASLT_BATCH_MODE_STRIDED)
            throw nb::value_error((where + "uses batch mode "
                                   + name_of(nb::cast(static_cast<hipblasLtBatchMode_t>(mode)))
                                   + "; matmul() supports only STRIDED batches")
                                      .c_str());
        int32_t order = layout_attr<int32_t>(l, HIPBLASLT_MATRIX_LAYOUT_ORDER);
        if(order != HIPBLASLT_ORDER_COL && order != HIPBLASLT_ORDER_ROW)
            throw nb::value_error((where + "has order "
                                   + name_of(nb::cast(static_cast<hipblasLtOrder_t>(order)))
                                   + "; matmul() supports only COL and ROW")
                                      .c_str());
        uint64_t rows   = layout_attr<uint64_t>(l, HIPBLASLT_MATRIX_LAYOUT_ROWS);
        uint64_t cols   = layout_attr<uint64_t>(l, HIPBLASLT_MATRIX_LAYOUT_COLS);
        int64_t  ld     = layout_attr<int64_t>(l, HIPBLASLT_MATRIX_LAYOUT_LD);
        int32_t  batch  = layout_attr<int32_t>(l, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT);
        int64_t  stride = layout_attr<int64_t>(l, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET);
        if(batch < 1)
            throw nb::value_error((where + "has a batch count of " + std::to_string(batch)
                                   + "; it must be at least 1")
                                      .c_str());
        if(ld < 0)
            throw nb::value_error((where + "has a negative leading dimension").c_str());
        if(stride < 0)
            throw nb::value_error((where + "has a negative batch stride").c_str());
        if(rows == 0 || cols == 0)
            return;
        uint64_t outer = order == HIPBLASLT_ORDER_ROW ? rows : cols;
        uint64_t inner = order == HIPBLASLT_ORDER_ROW ? cols : rows;
        if(outer > 1 && static_cast<uint64_t>(ld) < inner)
            throw nb::value_error((where + "has a leading dimension of " + std::to_string(ld)
                                   + ", smaller than the " + std::to_string(inner)
                                   + " elements it spans")
                                      .c_str());
        // Batches of D that overlap would overwrite each other's results. (C may overlap: it's
        // only read, and a zero stride broadcasts one C to every batch.)
        uint64_t extent      = 0;
        bool     extent_over = __builtin_mul_overflow(static_cast<uint64_t>(ld), outer - 1, &extent)
                           || __builtin_add_overflow(extent, inner, &extent);
        // Batches can also interleave: each takes its own rows of a shared leading dimension.
        uint64_t span = 0;
        bool     interleaved
            = static_cast<uint64_t>(stride) >= inner
              && !__builtin_mul_overflow(
                  static_cast<uint64_t>(stride), static_cast<uint64_t>(batch - 1), &span)
              && !__builtin_add_overflow(span, inner, &span) && span <= static_cast<uint64_t>(ld);
        if(output && batch > 1 && !extent_over && static_cast<uint64_t>(stride) < extent
           && !interleaved)
            throw nb::value_error((where + "has batches that overlap: a batch stride of "
                                   + std::to_string(stride)
                                   + " is smaller than one matrix, and the batches don't "
                                     "interleave within the leading dimension")
                                      .c_str());
        // The last element of the last batch, plus one, in bytes, checked for overflow.
        uint64_t itemsize = host_itemsize(type);
        uint64_t bytes = 0, term = 0;
        bool     overflow = __builtin_mul_overflow(static_cast<uint64_t>(ld), outer - 1, &bytes)
                        || __builtin_add_overflow(bytes, inner, &bytes);
        if(batch > 1)
            overflow = overflow
                       || __builtin_mul_overflow(
                           static_cast<uint64_t>(stride), static_cast<uint64_t>(batch - 1), &term)
                       || __builtin_add_overflow(bytes, term, &bytes);
        overflow = overflow || __builtin_mul_overflow(bytes, itemsize, &bytes);
        if(itemsize && (overflow || bytes > arr.nbytes()))
            throw nb::value_error(
                (where + "reaches "
                 + (overflow ? std::string("more than 2^64") : std::to_string(bytes))
                 + " bytes, but its DeviceArray has " + std::to_string(arr.nbytes()))
                    .c_str());
    }

    void matmul(Handle&                handle,
                MatmulDesc&            desc,
                nb::handle             alpha,
                DeviceArray&           a,
                MatrixLayout&          la,
                DeviceArray&           b,
                MatrixLayout&          lb,
                nb::handle             beta,
                DeviceArray&           c,
                MatrixLayout&          lc,
                DeviceArray&           d,
                MatrixLayout&          ld,
                const HeuristicResult& result,
                DeviceArray*           workspace,
                uintptr_t              stream_ptr)
    {
        int32_t mode    = 0;
        size_t  written = 0;
        HIPBLASLT_CHECK(hipblasLtMatmulDescGetAttribute(
            desc.raw(), HIPBLASLT_MATMUL_DESC_POINTER_MODE, &mode, sizeof(mode), &written));
        if(mode != HIPBLASLT_POINTER_MODE_HOST)
            throw nb::value_error(
                "matmul: alpha and beta are Python numbers, so POINTER_MODE must be HOST");
        check_scale_type(desc, "matmul");
        Scalar alpha_s = scalar(alpha, desc.scale_type(), "alpha");
        Scalar beta_s  = scalar(beta, desc.scale_type(), "beta");

        check_operand(a, la, "A");
        check_operand(b, lb, "B");
        check_operand(c, lc, "C");
        check_operand(d, ld, "D", true);

        // Whatever produced the solution (the heuristic, a listing, a check made for another
        // problem), check it against this problem, which also says what workspace it needs.
        hipblasLtMatmulAlgo_t algo   = result.algo.algo;
        size_t                need   = 0;
        auto                  status = hipblaslt_ext::matmulIsAlgoSupported(handle.raw(),
                                                           desc.raw(),
                                                           alpha_s.ptr(),
                                                           la.raw(),
                                                           lb.raw(),
                                                           beta_s.ptr(),
                                                           lc.raw(),
                                                           ld.raw(),
                                                           algo,
                                                           need);
        // hipBLASLt's check disagrees with its heuristic in two known ways: TF32 falls back to
        // FP32 solutions the check refuses as invalid, and the check doesn't support ROW-order
        // operands that hipblasLtMatmul rewrites. A solution the heuristic recommended keeps
        // the heuristic's answer and workspace in just those cases.
        auto is_row = [](const MatrixLayout& l) {
            return layout_attr<int32_t>(l, HIPBLASLT_MATRIX_LAYOUT_ORDER) == HIPBLASLT_ORDER_ROW;
        };
        bool known_disagreement
            = (status == HIPBLAS_STATUS_INVALID_VALUE
               && desc.compute_type() == HIPBLAS_COMPUTE_32F_FAST_TF32)
              || (status == HIPBLAS_STATUS_NOT_SUPPORTED && (is_row(la) || is_row(lb)));
        if(known_disagreement && result.algo.heuristic_rank)
            need = result.workspace_size;
        else if(status == HIPBLAS_STATUS_INVALID_VALUE)
            throw nb::value_error("matmul: this solution doesn't support this problem");
        else if(status == HIPBLAS_STATUS_NOT_SUPPORTED)
            throw nb::value_error(
                "matmul: hipBLASLt can't check a listed solution against this problem (it refuses "
                "ROW-order operands, for example); use one heuristic() recommends");
        else
            check_status(status, "hipblaslt_ext::matmulIsAlgoSupported");
        size_t have = workspace ? workspace->nbytes() : 0;
        if(have < need)
            throw nb::value_error(("matmul: this solution needs a workspace of "
                                   + std::to_string(need) + " bytes, and "
                                   + (workspace ? "the one given has " + std::to_string(have)
                                                : std::string("none was given")))
                                      .c_str());
        void* ws = workspace && have ? workspace->raw() : nullptr;

        auto stream = reinterpret_cast<hipStream_t>(stream_ptr);
        HIPBLASLT_CHECK(hipblasLtMatmul(handle.raw(),
                                        desc.raw(),
                                        alpha_s.ptr(),
                                        a.raw(),
                                        la.raw(),
                                        b.raw(),
                                        lb.raw(),
                                        beta_s.ptr(),
                                        c.raw(),
                                        lc.raw(),
                                        d.raw(),
                                        ld.raw(),
                                        &algo,
                                        ws,
                                        have,
                                        stream));
        // Results are visible to the host when matmul returns.
        HIP_CHECK(hipStreamSynchronize(stream));
    }
} // namespace

void init_matmul(nb::module_& m)
{
    nb::class_<Algo>(m, "Algo", "One hipBLASLt solution, as an opaque hipblasLtMatmulAlgo_t.")
        .def_ro("heuristic_rank",
                &Algo::heuristic_rank,
                "Position in heuristic()'s results (0 is its top pick), or None. Not hipBLASLt's "
                "catalog index.")
        .def_ro("solution_index",
                &Algo::solution_index,
                "hipBLASLt's catalog index. Good only within one library build: a retune moves "
                "it, so save solution_uid instead.")
        .def_ro("solution_uid",
                &Algo::solution_uid,
                "The SolutionUID, the identity to save. 0 means the solution has none (a kernel "
                "registered at runtime, a JIT kernel, or metadata without one).")
        .def_ro("checked_workspace",
                &Algo::checked_workspace,
                "Bytes of workspace ext.matmul_is_algo_supported() last reported, or None if "
                "it hasn't been checked.")
        .def("__repr__", [](const Algo& a) {
            return "Algo(solution_uid=" + format_uid(a.solution_uid)
                   + ", solution_index=" + std::to_string(a.solution_index) + ", heuristic_rank="
                   + (a.heuristic_rank ? std::to_string(*a.heuristic_rank) : "None") + ")";
        });

    nb::class_<HeuristicResult>(m, "HeuristicResult")
        .def_ro("algo", &HeuristicResult::algo)
        .def_ro("workspace_size",
                &HeuristicResult::workspace_size,
                "Bytes of workspace the heuristic said this solution needs for its problem. A "
                "listed solution's isn't for any particular problem; matmul() uses what hipBLASLt "
                "reports for its own.")
        .def_ro("waves_count", &HeuristicResult::waves_count);

    m.def("heuristic",
          &heuristic,
          nb::arg("handle"),
          nb::arg("desc"),
          nb::arg("a_layout"),
          nb::arg("b_layout"),
          nb::arg("c_layout"),
          nb::arg("d_layout"),
          nb::arg("preference"),
          nb::arg("max_results") = 32,
          "hipBLASLt's recommended solutions for a problem, best first. Results whose state isn't "
          "SUCCESS are dropped, and the count logged.");

    m.def("matmul",
          &matmul,
          nb::arg("handle"),
          nb::arg("desc"),
          nb::arg("alpha"),
          nb::arg("A"),
          nb::arg("a_layout"),
          nb::arg("B"),
          nb::arg("b_layout"),
          nb::arg("beta"),
          nb::arg("C"),
          nb::arg("c_layout"),
          nb::arg("D"),
          nb::arg("d_layout"),
          nb::arg("result"),
          nb::arg("workspace").none() = nb::none(),
          nb::arg("stream")           = 0,
          "D = alpha * op(A) @ op(B) + beta * C, with the solution in `result`. alpha and beta "
          "are Python numbers, passed in the descriptor's scale type. The solution is checked "
          "against "
          "this problem first, and the workspace must be at least what that check reports. "
          "Synchronizes the stream before returning.");
}
