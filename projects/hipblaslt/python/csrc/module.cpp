// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "init.hpp"
#include "status.hpp"

#include <hipblaslt/hipblaslt-version.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <optional>
#include <string>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace nb = nanobind;
using hipblaslt_py::HipblasLtError;

#define HIPBLASLT_PY_STR2(x) #x
#define HIPBLASLT_PY_STR(x) HIPBLASLT_PY_STR2(x)

namespace
{
    bool hip_available()
    {
        int count = 0;
        return hipGetDeviceCount(&count) == hipSuccess && count > 0;
    }

    // hipblasLtGetVersion's encoding: major * 100000 + minor * 100 + patch.
    constexpr int built_version_int = HIPBLASLT_VERSION_MAJOR * 100000
                                      + HIPBLASLT_VERSION_MINOR * 100 + HIPBLASLT_VERSION_PATCH;

    std::pair<int, std::string> built_library_version()
    {
        return {built_version_int, HIPBLASLT_PY_STR(HIPBLASLT_VERSION_TWEAK)};
    }

    // The file the dynamic linker loaded the code at `addr` from, or "" if it can't say.
    std::string module_path(const void* addr)
    {
#ifdef _WIN32
        HMODULE module = nullptr;
        if(!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                                   | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               static_cast<LPCWSTR>(addr),
                               &module))
            return "";
        std::wstring wide(32768, L'\0');
        DWORD        n = GetModuleFileNameW(module, wide.data(), static_cast<DWORD>(wide.size()));
        if(n == 0)
            return "";
        int len = WideCharToMultiByte(CP_UTF8, 0, wide.data(), n, nullptr, 0, nullptr, nullptr);
        std::string out(len, '\0');
        WideCharToMultiByte(CP_UTF8, 0, wide.data(), n, out.data(), len, nullptr, nullptr);
        return out;
#else
        // The file the maps show at `addr`: absolute, where dladdr gives the name the library
        // was loaded by, which is relative after dlopen("./libhipblaslt.so.1").
        const auto    a = reinterpret_cast<std::uintptr_t>(addr);
        std::ifstream maps("/proc/self/maps");
        std::string   line;
        while(std::getline(maps, line))
        {
            unsigned long long lo = 0, hi = 0;
            int                at = 0;
            if(std::sscanf(line.c_str(), "%llx-%llx %*s %*s %*s %*s %n", &lo, &hi, &at) < 2
               || a < lo || a >= hi)
                continue;
            std::string       path    = at > 0 ? line.substr(at) : std::string();
            const std::string deleted = " (deleted)";
            if(path.size() > deleted.size()
               && path.compare(path.size() - deleted.size(), deleted.size(), deleted) == 0)
                path.resize(path.size() - deleted.size());
            if(!path.empty() && path[0] == '/')
                return path;
            break;
        }
        Dl_info info{};
        if(!dladdr(addr, &info) || !info.dli_fname)
            return "";
        return info.dli_fname;
#endif
    }

    // Where hipblasLtCreate and hipGetDeviceCount really come from, as the dynamic linker bound
    // them for _core: the answer the import's checks are verified against. An address that
    // resolves to _core itself (an import thunk) is "", not a wrong answer.
    std::pair<std::string, std::string> bound_libraries()
    {
        const std::string self = module_path(reinterpret_cast<const void*>(&module_path));
        auto              of   = [&](const void* addr) {
            std::string path = module_path(addr);
            return path == self ? std::string() : path;
        };
        return {of(reinterpret_cast<const void*>(&hipblasLtCreate)),
                of(reinterpret_cast<const void*>(&hipGetDeviceCount))};
    }

    // hipblasLtGetVersion and hipblasLtGetGitRevision need a handle, and hipblasLtCreate exits
    // the process when there's no device, so this returns None without one.
    std::optional<std::pair<int, std::string>> loaded_library_version()
    {
        if(!hip_available())
            return std::nullopt;
        hipblasLtHandle_t handle = nullptr;
        HIPBLASLT_CHECK(hipblasLtCreate(&handle));
        int             version  = 0;
        char            rev[128] = {};
        hipblasStatus_t s1       = hipblasLtGetVersion(handle, &version);
        hipblasStatus_t s2       = hipblasLtGetGitRevision(handle, rev);
        hipblasStatus_t s3       = hipblasLtDestroy(handle);
        hipblaslt_py::check_status(s1, "hipblasLtGetVersion");
        hipblaslt_py::check_status(s2, "hipblasLtGetGitRevision");
        hipblaslt_py::check_status(s3, "hipblasLtDestroy");
        return std::make_pair(version, std::string(rev));
    }
} // namespace

NB_MODULE(_core, m)
{
    m.doc()               = "Low-level hipBLASLt bindings.";
    m.attr("__version__") = HIPBLASLT_PY_STR(HIPBLASLT_VERSION_MAJOR) "." HIPBLASLT_PY_STR(
        HIPBLASLT_VERSION_MINOR) "." HIPBLASLT_PY_STR(HIPBLASLT_VERSION_PATCH);

    nb::exception<HipblasLtError>(m, "HipblasLtError");

    m.def("hip_available", &hip_available, "Return True if at least one HIP device is visible.");
    m.def("_built_library_version",
          &built_library_version,
          "(version, git revision) of the hipBLASLt these bindings were compiled against.");
    m.def("_bound_libraries",
          &bound_libraries,
          "(hipBLASLt, HIP runtime): the files _core's calls are bound to, \"\" where unknown.");
    m.def("_loaded_library_version",
          &loaded_library_version,
          "(version, git revision) of the hipBLASLt loaded in this process, or None without a "
          "device. Creates and destroys a handle, so import never calls it.");
    m.def(
        "_raise_test_status",
        [](int code) { hipblaslt_py::check_status_code(code, "_raise_test_status"); },
        "Test hook: raise HipblasLtError for a nonzero status value, which needn't be one the "
        "installed header has.");

    init_enums(m);
    init_descriptors(m);
    init_device_array(m);
    init_matmul(m);
    init_ext(m);
}
