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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace hipblaslt_py;

namespace hipblaslt_py
{
    template <typename T>
    T desc_attr(const MatmulDesc& d, hipblasLtMatmulDescAttributes_t attr)
    {
        T      v{};
        size_t written = 0;
        HIPBLASLT_CHECK(hipblasLtMatmulDescGetAttribute(d.raw(), attr, &v, sizeof(v), &written));
        return v;
    }

    template <typename T>
    T layout_attr(const MatrixLayout& l, hipblasLtMatrixLayoutAttribute_t attr)
    {
        T      v{};
        size_t written = 0;
        HIPBLASLT_CHECK(hipblasLtMatrixLayoutGetAttribute(l.raw(), attr, &v, sizeof(v), &written));
        return v;
    }

    // Lock every object a call uses, in address order so two calls sharing objects can't
    // deadlock. Call without the GIL: nothing waits for one of these locks while holding it, which
    // is what makes taking the GIL back while holding them safe.
    std::vector<std::unique_lock<std::mutex>> lock_all(std::vector<std::mutex*> mutexes)
    {
        std::sort(mutexes.begin(), mutexes.end(), std::less<std::mutex*>{});
        mutexes.erase(std::unique(mutexes.begin(), mutexes.end()), mutexes.end());
        std::vector<std::unique_lock<std::mutex>> held;
        nb::gil_scoped_release                    release;
        for(std::mutex* m : mutexes)
            held.emplace_back(*m);
        return held;
    }

    // Whether a pointer attribute is set: 1 or 0, or -1 for a hipBLASLt that can't read it back
    // (before #16990).
    int64_t pointer_set(const MatmulDesc& desc, hipblasLtMatmulDescAttributes_t attr)
    {
        void*  v       = nullptr;
        size_t written = 0;
        auto   status  = hipblasLtMatmulDescGetAttribute(desc.raw(), attr, &v, sizeof(v), &written);
        if(status == HIPBLAS_STATUS_INVALID_VALUE)
            return -1;
        check_status(status, "hipblasLtMatmulDescGetAttribute");
        return v != nullptr;
    }

    // hipBLASLt can't read a scale mode back until one has been set, so that reads as -1.
    int64_t scale_mode(const MatmulDesc& desc, hipblasLtMatmulDescAttributes_t attr)
    {
        int32_t v       = 0;
        size_t  written = 0;
        auto    status = hipblasLtMatmulDescGetAttribute(desc.raw(), attr, &v, sizeof(v), &written);
        if(status == HIPBLAS_STATUS_INVALID_VALUE)
            return -1;
        check_status(status, "hipblasLtMatmulDescGetAttribute");
        return v;
    }

    Problem problem_of(const Handle&       handle,
                       const MatmulDesc&   desc,
                       const MatrixLayout& a,
                       const MatrixLayout& b,
                       const MatrixLayout& c,
                       const MatrixLayout& d)
    {
        Problem p = {{"TRANSA", desc_attr<int32_t>(desc, HIPBLASLT_MATMUL_DESC_TRANSA)},
                     {"TRANSB", desc_attr<int32_t>(desc, HIPBLASLT_MATMUL_DESC_TRANSB)},
                     {"EPILOGUE", desc_attr<int32_t>(desc, HIPBLASLT_MATMUL_DESC_EPILOGUE)},
                     {"A_SCALE_MODE", scale_mode(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE)},
                     {"B_SCALE_MODE", scale_mode(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE)},
                     {"whether A_SCALE_POINTER is set",
                      pointer_set(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER)},
                     {"whether B_SCALE_POINTER is set",
                      pointer_set(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER)},
                     {"whether C_SCALE_POINTER is set",
                      pointer_set(desc, HIPBLASLT_MATMUL_DESC_C_SCALE_POINTER)},
                     {"whether D_SCALE_POINTER is set",
                      pointer_set(desc, HIPBLASLT_MATMUL_DESC_D_SCALE_POINTER)},
                     {"whether AMAX_D_POINTER is set",
                      pointer_set(desc, HIPBLASLT_MATMUL_DESC_AMAX_D_POINTER)},
                     {"the device", handle.device()},
                     {"the compute type", desc.compute_type()},
                     {"the scale type", desc.scale_type()}};
        const std::pair<const char*, const MatrixLayout*> layouts[]
            = {{"A", &a}, {"B", &b}, {"C", &c}, {"D", &d}};
        for(auto [name, l] : layouts)
        {
            const std::string of = std::string(name) + "'s ";
            p.emplace_back(of + "type", layout_attr<uint32_t>(*l, HIPBLASLT_MATRIX_LAYOUT_TYPE));
            p.emplace_back(of + "order", layout_attr<int32_t>(*l, HIPBLASLT_MATRIX_LAYOUT_ORDER));
            p.emplace_back(of + "rows", layout_attr<uint64_t>(*l, HIPBLASLT_MATRIX_LAYOUT_ROWS));
            p.emplace_back(of + "columns", layout_attr<uint64_t>(*l, HIPBLASLT_MATRIX_LAYOUT_COLS));
            p.emplace_back(of + "leading dimension",
                           layout_attr<int64_t>(*l, HIPBLASLT_MATRIX_LAYOUT_LD));
            p.emplace_back(of + "batch count",
                           layout_attr<int32_t>(*l, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT));
            p.emplace_back(of + "batch stride",
                           layout_attr<int64_t>(*l, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET));
        }
        return p;
    }

    // Every epilogue that reads or writes AUX has this bit set (RELU_AUX, DRELU, GELU_AUX, DGELU,
    // SWISH_AUX_EXT, CLAMP_AUX_EXT and their BIAS and BGRAD forms); test_matmul.py checks it
    // against the bound names.
    constexpr int32_t epilogue_aux_bit = 128;

    // For an epilogue that uses AUX with a batch stride of 0, hipBLASLt computes the AUX stride as
    // EPILOGUE_AUX_LD times D's columns, and the kernel takes it as uint32_t. (The setter limits
    // AUX_LD and an explicit stride to 32 bits, but can't see the columns.) It computes the product
    // for every other epilogue too, where it only has to fit in a signed 64 bits.
    void check_aux_stride(const MatmulDesc& desc, const MatrixLayout& d, const char* caller)
    {
        bool uses_aux = desc_attr<int32_t>(desc, HIPBLASLT_MATMUL_DESC_EPILOGUE) & epilogue_aux_bit;
        // hipBLASLt couldn't read these back before #16990. That only matters for an epilogue
        // that uses AUX; otherwise there's nothing to check on such a hipBLASLt.
        auto aux = [&](hipblasLtMatmulDescAttributes_t attr,
                       const char*                     name) -> std::optional<int64_t> {
            int64_t v       = 0;
            size_t  written = 0;
            auto    status
                = hipblasLtMatmulDescGetAttribute(desc.raw(), attr, &v, sizeof(v), &written);
            if(status == HIPBLAS_STATUS_INVALID_VALUE)
            {
                if(!uses_aux)
                    return std::nullopt;
                throw nb::value_error((std::string(caller) + ": this hipBLASLt can't read " + name
                                       + " back, so the AUX stride can't be checked; an epilogue "
                                         "that uses AUX needs a hipBLASLt with #16990")
                                          .c_str());
            }
            check_status(status, "hipblasLtMatmulDescGetAttribute");
            return v;
        };
        auto batch_stride
            = aux(HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE, "EPILOGUE_AUX_BATCH_STRIDE");
        if(!batch_stride || *batch_stride != 0)
            return;
        auto aux_ld = aux(HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, "EPILOGUE_AUX_LD");
        if(!aux_ld)
            return;
        uint64_t cols   = layout_attr<uint64_t>(d, HIPBLASLT_MATRIX_LAYOUT_COLS);
        uint64_t stride = 0;
        // The kernel takes the stride as uint32_t. hipBLASLt computes the signed product even
        // for an epilogue that doesn't use it, so that must at least not overflow.
        uint64_t limit = uses_aux ? UINT32_MAX : INT64_MAX;
        if(__builtin_mul_overflow(static_cast<uint64_t>(*aux_ld), cols, &stride) || stride > limit)
            throw nb::value_error(
                (std::string(caller) + ": EPILOGUE_AUX_BATCH_STRIDE is 0, so hipBLASLt computes "
                 + "EPILOGUE_AUX_LD times D's columns (" + std::to_string(*aux_ld) + " x "
                 + std::to_string(cols) + "), which "
                 + (uses_aux ? "doesn't fit in the 32 bits the kernel takes"
                             : "overflows the signed 64-bit product, even for an epilogue that "
                               "doesn't use AUX"))
                    .c_str());
    }

    // A size in a recorded Problem: what hipBLASLt's own support check covers.
    bool is_size(const std::string& field)
    {
        for(std::string end :
            {"rows", "columns", "leading dimension", "batch count", "batch stride"})
            if(field.size() >= end.size()
               && field.compare(field.size() - end.size(), end.size(), end) == 0)
                return true;
        return false;
    }

    // Raise if a recorded value has changed, comparing only the sizes or only the rest.
    void check_problem(const Problem& recorded, const Problem& now, bool sizes)
    {
        for(size_t i = 0; i < now.size(); ++i)
            if(is_size(now[i].first) == sizes && now[i].second != recorded[i].second)
                throw nb::value_error((std::string("matmul: this result is from heuristic() for a "
                                                   "different problem: ")
                                       + now[i].first + " has changed since; ask heuristic() again")
                                          .c_str());
    }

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
        // NumPy 1.x's bool supplies an integer through __index__.
        static nb::handle np_bool
            = nb::object(nb::module_::import_("numpy").attr("bool_")).release();
        PyObject* o              = value.ptr();
        bool      index          = PyIndex_Check(o);
        auto      from_ml_dtypes = [](PyObject* o) {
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
        if(PyBool_Check(o) || nb::isinstance(value, np_bool)
           || !(index || nb::isinstance(value, real) || from_ml_dtypes(o)))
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
        // A type wider than a double (NumPy's longdouble, a Fraction) can hold a finite value
        // that became an infinity, or a nonzero one that became zero.
        if((std::isinf(v) || v == 0.0) && !index && !PyFloat_CheckExact(o))
        {
            nb::object back = nb::steal(PyFloat_FromDouble(v));
            int        same = PyObject_RichCompareBool(o, back.ptr(), Py_EQ);
            if(same < 0)
                throw nb::python_error();
            if(!same)
                throw nb::value_error((what + " doesn't fit in a float64").c_str());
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
            // A Fraction, say, can be off an integer by less than a double can show.
            if(!PyLong_Check(value.ptr()) && !PyFloat_Check(value.ptr()))
            {
                nb::object back = nb::steal(PyLong_FromLong(s.i32));
                int        same = PyObject_RichCompareBool(value.ptr(), back.ptr(), Py_EQ);
                if(same < 0)
                    throw nb::python_error();
                if(!same)
                    throw nb::value_error(
                        (what + " must be an int32 for an int32 scale type").c_str());
            }
            return s;
        }
        default:
            throw nb::value_error((std::string(caller) + ": scale type "
                                   + nb::cast<std::string>(nb::str(nb::cast(scale_type)))
                                   + " isn't supported yet; use R_32F, R_64F or R_32I")
                                      .c_str());
        }
    }

    void check_pointer_mode(const MatmulDesc& desc, const char* caller)
    {
        if(desc_attr<int32_t>(desc, HIPBLASLT_MATMUL_DESC_POINTER_MODE)
           != HIPBLASLT_POINTER_MODE_HOST)
            throw nb::value_error((std::string(caller)
                                   + ": alpha and beta are Python numbers, so POINTER_MODE must "
                                     "be HOST")
                                      .c_str());
    }

    void check_layout(const MatrixLayout& l, const char* name, const char* caller, bool output)
    {
        auto type
            = static_cast<hipDataType>(layout_attr<uint32_t>(l, HIPBLASLT_MATRIX_LAYOUT_TYPE));
        const std::string where = std::string(caller) + ": " + name + "'s layout ";
        int32_t           mode  = layout_attr<int32_t>(l, HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE);
        if(mode != HIPBLASLT_BATCH_MODE_STRIDED)
            throw nb::value_error((where + "uses batch mode "
                                   + name_of(nb::cast(static_cast<hipblasLtBatchMode_t>(mode)))
                                   + "; matmul() supports only STRIDED batches")
                                      .c_str());
        int32_t order = layout_attr<int32_t>(l, HIPBLASLT_MATRIX_LAYOUT_ORDER);
        // hipBLASLt takes ROW order for A and B only.
        bool c_or_d = output || std::string(name) == "C";
        if(order != HIPBLASLT_ORDER_COL && (c_or_d || order != HIPBLASLT_ORDER_ROW))
            throw nb::value_error(
                (where + "has order " + name_of(nb::cast(static_cast<hipblasLtOrder_t>(order)))
                 + (c_or_d ? "; C and D must be COL" : "; matmul() supports only COL and ROW"))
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
        // A C with a leading dimension of 0 broadcasts one column to every column of D.
        bool broadcast = ld == 0 && !output && std::string(name) == "C";
        if(outer > 1 && static_cast<uint64_t>(ld) < inner && !broadcast)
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
            throw nb::value_error((where
                                   + "has a batch layout matmul() doesn't support: a batch "
                                     "stride of "
                                   + std::to_string(stride)
                                   + " is smaller than one matrix, and the batches don't "
                                     "interleave within the leading dimension (matmul() takes "
                                     "only those two patterns, so overlapping batches can't "
                                     "overwrite each other)")
                                      .c_str());
        if(host_itemsize(type) == 0)
            throw nb::value_error((where + "has type "
                                   + nb::cast<std::string>(nb::str(nb::cast(type)))
                                   + ", whose size matmul() can't check")
                                      .c_str());
    }

    // op(A) is m x k, op(B) is k x n, and C and D are m x n, with m and n from D.
    void check_dimensions(const MatmulDesc&   desc,
                          const MatrixLayout& la,
                          const MatrixLayout& lb,
                          const MatrixLayout& lc,
                          const MatrixLayout& ld,
                          const char*         caller)
    {
        auto dims = [](const MatrixLayout& l) {
            return std::make_pair(layout_attr<uint64_t>(l, HIPBLASLT_MATRIX_LAYOUT_ROWS),
                                  layout_attr<uint64_t>(l, HIPBLASLT_MATRIX_LAYOUT_COLS));
        };
        auto op = [](std::pair<uint64_t, uint64_t> rc, int32_t trans) {
            return trans == HIPBLAS_OP_N ? rc : std::make_pair(rc.second, rc.first);
        };
        auto text = [](std::pair<uint64_t, uint64_t> rc) {
            return std::to_string(rc.first) + "x" + std::to_string(rc.second);
        };
        const std::string prefix = std::string(caller) + ": ";
        auto [m, n]              = dims(ld);
        auto     a = op(dims(la), desc_attr<int32_t>(desc, HIPBLASLT_MATMUL_DESC_TRANSA));
        auto     b = op(dims(lb), desc_attr<int32_t>(desc, HIPBLASLT_MATMUL_DESC_TRANSB));
        auto     c = dims(lc);
        uint64_t k = a.second;
        if(a.first != m)
            throw nb::value_error(
                (prefix + "op(A) is " + text(a) + ", but D has " + std::to_string(m) + " rows")
                    .c_str());
        if(b != std::make_pair(k, n))
            throw nb::value_error(
                (prefix + "op(B) is " + text(b) + ", but op(A) and D make it " + text({k, n}))
                    .c_str());
        if(c != std::make_pair(m, n))
            throw nb::value_error(
                (prefix + "C is " + text(c) + ", but D is " + text({m, n})).c_str());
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
        // Another thread can't change the descriptor, layouts or preference meanwhile.
        auto held = lock_all(
            {&desc.mutex(), &a.mutex(), &b.mutex(), &c.mutex(), &d.mutex(), &pref.mutex()});
        check_aux_stride(desc, d, "heuristic");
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
        Problem                      problem = problem_of(handle, desc, a, b, c, d);
        for(int i = 0; i < returned; ++i)
        {
            if(raw[i].state != HIPBLAS_STATUS_SUCCESS)
            {
                ++dropped;
                continue;
            }
            out.push_back(to_result(handle, raw[i], static_cast<int>(out.size())));
            out.back().problem = problem;
        }
        if(dropped)
            nb::module_::import_("logging")
                .attr("getLogger")("hipblaslt")
                .attr("info")("heuristic: dropped %d of %d results whose state wasn't SUCCESS",
                              dropped,
                              returned);
        return out;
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
        check_layout(l, name, "matmul", output);
        const std::string where = std::string("matmul: ") + name + "'s layout ";
        uint64_t          rows  = layout_attr<uint64_t>(l, HIPBLASLT_MATRIX_LAYOUT_ROWS);
        uint64_t          cols  = layout_attr<uint64_t>(l, HIPBLASLT_MATRIX_LAYOUT_COLS);
        if(rows == 0 || cols == 0)
            return;
        int32_t  order    = layout_attr<int32_t>(l, HIPBLASLT_MATRIX_LAYOUT_ORDER);
        int64_t  ld       = layout_attr<int64_t>(l, HIPBLASLT_MATRIX_LAYOUT_LD);
        int32_t  batch    = layout_attr<int32_t>(l, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT);
        int64_t  stride   = layout_attr<int64_t>(l, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET);
        uint64_t outer    = order == HIPBLASLT_ORDER_ROW ? rows : cols;
        uint64_t inner    = order == HIPBLASLT_ORDER_ROW ? cols : rows;
        uint64_t itemsize = host_itemsize(type);
        // The last element of the last batch, plus one, in bytes, checked for overflow.
        uint64_t bytes = 0, term = 0;
        bool     overflow = __builtin_mul_overflow(static_cast<uint64_t>(ld), outer - 1, &bytes)
                        || __builtin_add_overflow(bytes, inner, &bytes);
        if(batch > 1)
            overflow = overflow
                       || __builtin_mul_overflow(
                           static_cast<uint64_t>(stride), static_cast<uint64_t>(batch - 1), &term)
                       || __builtin_add_overflow(bytes, term, &bytes);
        overflow = overflow || __builtin_mul_overflow(bytes, itemsize, &bytes);
        if(overflow || bytes > arr.nbytes())
            throw nb::value_error(
                (where + "reaches "
                 + (overflow ? std::string("more than 2^64") : std::to_string(bytes))
                 + " bytes, but its DeviceArray has " + std::to_string(arr.nbytes()))
                    .c_str());
    }

    // The GEMM writes D and the workspace while it still reads A, B and C, so a buffer it writes
    // can't be one it reads. C and D can be one buffer, but only with one layout: otherwise a
    // batch can overwrite C that another batch still reads.
    void check_shared_buffers(const DeviceArray&  a,
                              const DeviceArray&  b,
                              const DeviceArray&  c,
                              const MatrixLayout& lc,
                              const DeviceArray&  d,
                              const MatrixLayout& ld,
                              const DeviceArray*  workspace)
    {
        // Each DeviceArray owns its own memory, so only the same array can share it.
        if(&d == &a || &d == &b)
            throw nb::value_error("matmul: D can't be the same buffer as A or B");
        if(workspace == &a || workspace == &b || workspace == &c || workspace == &d)
            throw nb::value_error("matmul: the workspace can't be one of the operands");
        if(&c != &d)
            return;
        auto key = [](const MatrixLayout& l) {
            return std::make_tuple(
                layout_attr<uint64_t>(l, HIPBLASLT_MATRIX_LAYOUT_ROWS),
                layout_attr<uint64_t>(l, HIPBLASLT_MATRIX_LAYOUT_COLS),
                layout_attr<int64_t>(l, HIPBLASLT_MATRIX_LAYOUT_LD),
                layout_attr<int32_t>(l, HIPBLASLT_MATRIX_LAYOUT_ORDER),
                layout_attr<int32_t>(l, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT),
                layout_attr<int64_t>(l, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET));
        };
        if(key(lc) != key(ld))
            throw nb::value_error(
                "matmul: C and D are the same buffer, so their layouts must match");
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
        // Converting alpha and beta can run Python code (a __float__, say), so they're converted
        // before anything that code could change is checked. The compute and scale types are
        // fixed when the descriptor is created.
        check_scale_type(desc, "matmul");
        Scalar alpha_s = scalar(alpha, desc.scale_type(), "alpha");
        Scalar beta_s  = scalar(beta, desc.scale_type(), "beta");

        // Hold the handle, every buffer, the descriptor and the layouts until the GEMM is done, so
        // no other thread can close, free or change one in between. Calls on one handle then also
        // run one at a time, as hipBLASLt needs before a handle moves to another stream.
        std::vector<std::mutex*> mutexes{&handle.mutex(),
                                         &a.mutex(),
                                         &b.mutex(),
                                         &c.mutex(),
                                         &d.mutex(),
                                         &desc.mutex(),
                                         &la.mutex(),
                                         &lb.mutex(),
                                         &lc.mutex(),
                                         &ld.mutex()};
        if(workspace)
            mutexes.push_back(&workspace->mutex());
        auto held = lock_all(mutexes);

        // The checks run with the GIL and every lock held.
        check_pointer_mode(desc, "matmul");
        check_operand(a, la, "A");
        check_operand(b, lb, "B");
        check_operand(c, lc, "C");
        check_operand(d, ld, "D", true);
        check_dimensions(desc, la, lb, lc, ld, "matmul");
        check_shared_buffers(a, b, c, lc, d, ld, workspace);
        check_aux_stride(desc, ld, "matmul");

        // A heuristic result records the problem it was recommended for. Everything but the sizes
        // must still match; the sizes are checked below, unless hipBLASLt's own check approves.
        std::optional<Problem> now;
        if(result.problem)
        {
            now = problem_of(handle, desc, la, lb, lc, ld);
            check_problem(*result.problem, *now, false);
        }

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
        else if(status == HIPBLAS_STATUS_NOT_SUPPORTED && !result.algo.heuristic_rank)
            throw nb::value_error(
                "matmul: hipBLASLt can't check a listed solution against this problem (it refuses "
                "ROW-order operands, for example); use one heuristic() recommends");
        else
            check_status(status, "hipblaslt_ext::matmulIsAlgoSupported");
        // With fixed-point emulation, the heuristic reports the emulation's workspace for its own
        // sizes, which can be more than the native kernel's that matmulIsAlgoSupported reports; a
        // smaller buffer would make the launch fall back to the native kernel.
        bool emulated = desc.compute_type() == HIPBLAS_COMPUTE_32F_EMULATED_FIXEDPOINT
                        || desc.compute_type() == HIPBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT;
        if(result.algo.heuristic_rank && emulated)
            need = std::max(need, result.workspace_size);
        // In the two fallbacks above, and for fixed-point emulation (whose workspace comes from
        // the heuristic's sizes rather than matmulIsAlgoSupported), sizes must still match.
        if(now && (status != HIPBLAS_STATUS_SUCCESS || emulated))
            check_problem(*result.problem, *now, true);
        size_t have = workspace ? workspace->nbytes() : 0;
        if(have < need)
            throw nb::value_error(("matmul: this solution needs a workspace of "
                                   + std::to_string(need) + " bytes, and "
                                   + (workspace ? "the one given has " + std::to_string(have)
                                                : std::string("none was given")))
                                      .c_str());
        // matmul() synchronizes the stream, which would invalidate a capture in progress, so
        // refuse before queueing anything.
        auto                   stream  = reinterpret_cast<hipStream_t>(stream_ptr);
        hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
        HIP_CHECK(hipStreamIsCapturing(stream, &capture));
        if(capture != hipStreamCaptureStatusNone)
            throw nb::value_error("matmul: the stream is capturing, and matmul() synchronizes "
                                  "its stream before returning");
        void* ws = workspace && have ? workspace->raw() : nullptr;

        // The launch and the wait run without the GIL: hipBLASLt can wait on the stream inside the
        // launch (fixed-point emulation's NaN check, HIPBLASLT_CHECK_SYNCHRONIZER), and a Python
        // callback queued there needs the GIL. Everything they use is locked.
        hipblasLtHandle_t raw_handle = handle.raw();
        const void *      pa = a.raw(), *pb = b.raw(), *pc = c.raw();
        void*             pd = d.raw();
        hipblasStatus_t   launched;
        hipError_t        synced;
        {
            nb::gil_scoped_release release;
            launched = hipblasLtMatmul(raw_handle,
                                       desc.raw(),
                                       alpha_s.ptr(),
                                       pa,
                                       la.raw(),
                                       pb,
                                       lb.raw(),
                                       beta_s.ptr(),
                                       pc,
                                       lc.raw(),
                                       pd,
                                       ld.raw(),
                                       &algo,
                                       ws,
                                       have,
                                       stream);
            // Wait even after a failed launch: part of the work may be queued, still using the
            // buffers.
            synced = hipStreamSynchronize(stream);
        }
        check_status(launched, "hipblasLtMatmul");
        check_hip(synced, "hipStreamSynchronize");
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
