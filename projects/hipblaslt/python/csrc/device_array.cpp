// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// DeviceArray, with every host transfer validated here rather than in Python, so calling
// _core directly gets the same checks as the hipblaslt wrapper.
#include "device_array.hpp"
#include "init.hpp"
#include "status.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace nb = nanobind;

namespace hipblaslt_py
{

    DeviceArray::DeviceArray(size_t nbytes, hipDataType dtype, std::vector<int64_t> shape)
        : nbytes_(nbytes)
        , dtype_(dtype)
        , shape_(std::move(shape))
    {
        if(nbytes_ > 0)
        {
            void* p = nullptr;
            HIP_CHECK(hipMalloc(&p, nbytes_));
            d_ = p;
        }
    }

    DeviceArray::~DeviceArray()
    {
        free_nothrow();
    }

    void DeviceArray::free_nothrow() noexcept
    {
        freed_  = true;
        void* p = d_.exchange(nullptr);
        if(!p)
        {
            return;
        }

        // During finalization, a HIP callback cannot re-enter Python. Leave any
        // remaining allocation to process teardown.
#if PY_VERSION_HEX >= 0x030D0000
        if(Py_IsFinalizing())
#else
        if(_Py_IsFinalizing())
#endif
            return;
        // hipFree can wait for a Python callback. Release the GIL while the
        // interpreter still allows callbacks to run.
        if(PyGILState_Check())
        {
            nb::gil_scoped_release release;
            hipFree(p);
        }
        else
            hipFree(p);
    }

    void DeviceArray::free()
    {
        std::lock_guard<std::mutex> lock(mu_);
        freed_ = true;
        if(d_)
        {
            // hipFree can refuse (during stream capture, say); the array keeps its memory, so
            // the caller can free it again later.
            hipError_t err = hipFree(d_);
            if(err != hipSuccess)
            {
                freed_ = false;
                check_hip(err, "hipFree");
            }
            d_ = nullptr;
        }
    }

    void* DeviceArray::raw() const
    {
        // free() sets freed_ before clearing d_, so reading d_ first can't return a cleared one
        // for an array that isn't freed.
        void* p = d_;
        if(freed_)
            throw HipblasLtError("this DeviceArray has been freed");
        return p;
    }

    void DeviceArray::copy_from_host(const void* src, size_t nbytes)
    {
        std::lock_guard<std::mutex> lock(mu_);
        void*                       dst = raw();
        if(nbytes != nbytes_)
            throw nb::value_error(("copy_from_host: the host array has " + std::to_string(nbytes)
                                   + " bytes, and this DeviceArray has " + std::to_string(nbytes_))
                                      .c_str());
        if(nbytes)
            HIP_CHECK(hipMemcpy(dst, src, nbytes, hipMemcpyHostToDevice));
    }

    void DeviceArray::copy_to_host(void* dst, size_t nbytes) const
    {
        std::lock_guard<std::mutex> lock(mu_);
        const void*                 src = raw();
        if(nbytes != nbytes_)
            throw nb::value_error(("copy_to_host: the host array has " + std::to_string(nbytes)
                                   + " bytes, and this DeviceArray has " + std::to_string(nbytes_))
                                      .c_str());
        if(nbytes)
            HIP_CHECK(hipMemcpy(dst, src, nbytes, hipMemcpyDeviceToHost));
    }

} // namespace hipblaslt_py

namespace
{
    using namespace hipblaslt_py;

    // The NumPy dtype name each supported hipDataType holds, and its size. An ml_dtypes array
    // (bfloat16, float8_*) arrives with its own DLPack type code where NumPy, ml_dtypes and
    // nanobind support those codes, and otherwise as a same-width unsigned view plus its name.
    struct HostType
    {
        const char* name;
        size_t      itemsize;
    };

    const std::map<hipDataType, HostType>& host_types()
    {
        static const std::map<hipDataType, HostType> t = {
            {HIP_R_32F, {"float32", 4}},
            {HIP_R_64F, {"float64", 8}},
            {HIP_R_16F, {"float16", 2}},
            {HIP_R_16BF, {"bfloat16", 2}},
            {HIP_R_8I, {"int8", 1}},
            {HIP_R_32I, {"int32", 4}},
            {HIP_R_8F_E4M3, {"float8_e4m3fn", 1}},
            {HIP_R_8F_E5M2, {"float8_e5m2", 1}},
            {HIP_R_8F_E4M3_FNUZ, {"float8_e4m3fnuz", 1}},
            {HIP_R_8F_E5M2_FNUZ, {"float8_e5m2fnuz", 1}},
        };
        return t;
    }

    // The types that may arrive as an unsigned view plus a name.
    bool is_ml_dtypes_name(const std::string& name)
    {
        return name == "bfloat16" || name.rfind("float8_", 0) == 0;
    }

    std::string numpy_name(const nb::dlpack::dtype& d)
    {
        // DLPack's codes, by number, so older nanobind releases without the fp8 names compile.
        switch(d.code)
        {
        case 0:
            return "int" + std::to_string(d.bits);
        case 1:
            return "uint" + std::to_string(d.bits);
        case 2:
            return "float" + std::to_string(d.bits);
        case 4:
            return d.bits == 16 ? "bfloat16" : "an unknown bfloat";
        case 6:
            return "bool";
        case 10:
            return "float8_e4m3fn";
        case 11:
            return "float8_e4m3fnuz";
        case 12:
            return "float8_e5m2";
        case 13:
            return "float8_e5m2fnuz";
        default:
            return "an unsupported-type (DLPack code " + std::to_string(d.code) + ")";
        }
    }

    std::string a_or_an(const std::string& word)
    {
        if(word.rfind("an ", 0) == 0)
            return word;
        // "a uint8", "an int8": a leading u here is pronounced "you".
        bool vowel = !word.empty() && std::string("aeio").find(word[0]) != std::string::npos;
        return (vowel ? "an " : "a ") + word;
    }

    // Any CPU array. The checks below refuse what can't be copied as is, with a message that
    // says why, rather than nanobind's generic one.
    using HostArray = nb::ndarray<nb::ro, nb::device::cpu>;
    using HostOut   = nb::ndarray<nb::device::cpu>;

    template <typename A>
    bool c_contiguous(const A& arr)
    {
        for(size_t i = 0; i < arr.ndim(); ++i)
            if(arr.shape(i) == 0)
                return true;
        int64_t expected = 1;
        for(size_t i = arr.ndim(); i-- > 0;)
        {
            if(arr.shape(i) != 1 && arr.stride(i) != expected)
                return false;
            expected *= static_cast<int64_t>(arr.shape(i));
        }
        return true;
    }

    template <typename A>
    std::vector<int64_t> shape_of(const A& arr)
    {
        std::vector<int64_t> s;
        for(size_t i = 0; i < arr.ndim(); ++i)
            s.push_back(static_cast<int64_t>(arr.shape(i)));
        return s;
    }

    std::string shape_text(const std::vector<int64_t>& s)
    {
        std::string out = "(";
        for(size_t i = 0; i < s.size(); ++i)
            out += (i ? ", " : "") + std::to_string(s[i]);
        return out + (s.size() == 1 ? ",)" : ")");
    }

    std::string type_name(hipDataType dtype)
    {
        return nb::cast<std::string>(nb::str(nb::cast(dtype)));
    }

    // Check a host array against a DeviceArray's type, before any HIP call.
    template <typename A>
    void check_host_array(const A&                          arr,
                          hipDataType                       dtype,
                          const std::optional<std::string>& host_dtype,
                          const char*                       what)
    {
        if(!c_contiguous(arr))
            throw nb::type_error(
                (std::string(what) + ": the array must be C-contiguous; "
                 + (std::string(what) == "copy_to_host"
                        ? "copy into tmp = np.empty(out.shape, out.dtype), then out[...] = tmp"
                        : "pass np.ascontiguousarray(a) to copy it first"))
                    .c_str());
        auto it = host_types().find(dtype);
        if(it == host_types().end())
            throw nb::value_error(
                (std::string(what) + ": DeviceArray doesn't support " + type_name(dtype) + " yet")
                    .c_str());
        const HostType& want = it->second;
        auto            host = arr.dtype();
        if(host.lanes != 1)
            throw nb::value_error((std::string(what) + ": expected a scalar dtype; DLPack reports "
                                   + std::to_string(host.lanes) + " lanes")
                                      .c_str());
        std::string got = numpy_name(host);
        if(host_dtype)
        {
            // An ml_dtypes array, passed as its same-width unsigned view.
            if(!is_ml_dtypes_name(*host_dtype))
                throw nb::value_error((std::string(what) + ": host_dtype names a supported "
                                       + "ml_dtypes type (bfloat16 or float8_*), not "
                                       + *host_dtype)
                                          .c_str());
            std::string wire = "uint" + std::to_string(want.itemsize * 8);
            if(got != wire)
                throw nb::value_error((std::string(what) + ": host_dtype is given, so the array "
                                       + "must be its " + wire + " view, not " + got)
                                          .c_str());
            got = *host_dtype;
        }
        if(got != want.name)
            throw nb::value_error((std::string(what) + ": " + a_or_an(got) + " array can't go into "
                                   + a_or_an(type_name(dtype)) + " DeviceArray, which holds "
                                   + want.name)
                                      .c_str());
        if(host.bits != want.itemsize * 8)
            throw nb::value_error((std::string(what) + ": " + want.name + " requires "
                                   + std::to_string(want.itemsize * 8) + " bits per element; got "
                                   + std::to_string(host.bits))
                                      .c_str());
    }

    template <typename A>
    void check_shape(const A& arr, const DeviceArray& self, const char* what)
    {
        auto got = shape_of(arr);
        if(got != self.shape())
            throw nb::value_error((std::string(what) + ": the host array's shape is "
                                   + shape_text(got) + ", and this DeviceArray's is "
                                   + shape_text(self.shape()))
                                      .c_str());
    }
} // namespace

size_t hipblaslt_py::host_itemsize(hipDataType dtype)
{
    auto it = host_types().find(dtype);
    return it == host_types().end() ? 0 : it->second.itemsize;
}

void init_device_array(nb::module_& m)
{
    nb::class_<DeviceArray>(m, "DeviceArray", "Device memory holding one hipBLASLt data type.")
        .def_static(
            "from_numpy",
            [](HostArray arr, hipDataType dtype, std::optional<std::string> host_dtype) {
                check_host_array(arr, dtype, host_dtype, "from_numpy");
                auto da = std::make_unique<DeviceArray>(arr.nbytes(), dtype, shape_of(arr));
                {
                    nb::gil_scoped_release release;
                    da->copy_from_host(arr.data(), arr.nbytes());
                }
                return da.release();
            },
            nb::arg("arr").noconvert(),
            nb::arg("dtype"),
            nb::arg("host_dtype") = nb::none(),
            nb::rv_policy::take_ownership,
            "Copy a C-contiguous NumPy array to the device. Its dtype must match `dtype`. An "
            "ml_dtypes array can also be passed as its same-width unsigned view with its dtype "
            "name as `host_dtype` (hipblaslt.from_numpy does this).")
        .def_static(
            "empty",
            [](std::vector<int64_t> shape, hipDataType dtype) {
                auto it = host_types().find(dtype);
                if(it == host_types().end())
                    throw nb::value_error(
                        ("empty: DeviceArray doesn't support " + type_name(dtype) + " yet")
                            .c_str());
                size_t bytes = it->second.itemsize;
                for(int64_t d : shape)
                {
                    if(d < 0)
                        throw nb::value_error("empty: a shape can't have negative dimensions");
                    if(__builtin_mul_overflow(bytes, static_cast<size_t>(d), &bytes))
                        throw nb::value_error("empty: that shape needs more than 2^64 bytes");
                }
                return new DeviceArray(bytes, dtype, std::move(shape));
            },
            nb::arg("shape"),
            nb::arg("dtype"),
            nb::rv_policy::take_ownership,
            "Allocate an uninitialized DeviceArray, for outputs and workspaces.")
        .def(
            "copy_from_host",
            [](DeviceArray& self, HostArray arr, std::optional<std::string> host_dtype) {
                check_host_array(arr, self.dtype(), host_dtype, "copy_from_host");
                check_shape(arr, self, "copy_from_host");
                nb::gil_scoped_release release;
                self.copy_from_host(arr.data(), arr.nbytes());
            },
            nb::arg("arr").noconvert(),
            nb::arg("host_dtype") = nb::none())
        .def(
            "copy_to_host",
            [](DeviceArray& self, nb::handle obj, std::optional<std::string> host_dtype) {
                nb::module_ numpy   = nb::module_::import_("numpy");
                nb::object  ndarray = numpy.attr("ndarray");
                if(!PyObject_TypeCheck(obj.ptr(), reinterpret_cast<PyTypeObject*>(ndarray.ptr())))
                    throw nb::type_error("copy_to_host: out must be a writable NumPy array on the "
                                         "CPU");
                // For an ndarray, asarray shares the same storage and strips any subclass
                // export hooks. Validate the destination view itself.
                nb::object array = numpy.attr("asarray")(obj);
                HostOut    out;
                if(!nb::try_cast(array, out, false))
                    throw nb::type_error("copy_to_host: out must be a writable NumPy array on the "
                                         "CPU");
                check_host_array(out, self.dtype(), host_dtype, "copy_to_host");
                check_shape(out, self, "copy_to_host");
                nb::gil_scoped_release release;
                self.copy_to_host(out.data(), out.nbytes());
            },
            nb::arg("out").noconvert(),
            nb::arg("host_dtype") = nb::none())
        .def("free",
             &DeviceArray::free,
             nb::call_guard<nb::gil_scoped_release>(),
             "Release the device memory after any in-flight copy. If a stream capture prevents "
             "the release, keep the array alive and retry after capture.")
        .def_prop_ro("freed", &DeviceArray::freed)
        .def_prop_ro(
            "ptr",
            [](const DeviceArray& a) { return reinterpret_cast<uintptr_t>(a.raw()); },
            "Borrow the device address. Keep the array alive and delay free() until "
            "operations using the address finish.")
        .def_prop_ro("nbytes", &DeviceArray::nbytes)
        .def_prop_ro("dtype", &DeviceArray::dtype)
        .def_prop_ro("shape",
                     [](const DeviceArray& a) {
                         nb::list out;
                         for(auto v : a.shape())
                             out.append(v);
                         return nb::tuple(out);
                     })
        .def(
            "__enter__",
            [](DeviceArray& self) -> DeviceArray& { return self; },
            nb::rv_policy::reference)
        .def("__exit__", [](DeviceArray& self, nb::args) {
            nb::gil_scoped_release release;
            self.free();
        });

    m.def(
        "_host_types",
        []() {
            std::map<int, std::pair<std::string, size_t>> out;
            for(const auto& [dtype, t] : host_types())
                out[static_cast<int>(dtype)] = {t.name, t.itemsize};
            return out;
        },
        "{DataType value: (NumPy dtype name, itemsize)} for the types DeviceArray holds.");
}
