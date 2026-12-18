// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "runtime/hip_runtime.h"
#include "core/env.h"
#include "core/secure_env.h"

#include <array>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <type_traits>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace jitkc::hip
{

namespace
{

#if defined(_WIN32)
// The HIP SDK's runtime DLL carries the major version in its name; an unversioned name is a fallback.
const std::array<const char*, 3> NAMES = {"amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"};

std::wstring toWidePath(const char* name)
{
    if(name == nullptr || name[0] == '\0')
    {
        return {};
    }
    int len = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, name, -1, nullptr, 0);
    UINT cp = CP_UTF8;
    DWORD flags = MB_ERR_INVALID_CHARS;
    if(len <= 0)
    {
        cp = CP_ACP;
        flags = 0;
        len = ::MultiByteToWideChar(cp, flags, name, -1, nullptr, 0);
    }
    if(len <= 1)
    {
        return {};
    }
    std::wstring w(static_cast<size_t>(len), L'\0');
    ::MultiByteToWideChar(cp, flags, name, -1, w.data(), len);
    w.resize(static_cast<size_t>(len - 1));
    return w;
}
void* findLoaded(const char* name)
{
    const std::wstring w = toWidePath(name);
    return w.empty() ? nullptr : reinterpret_cast<void*>(::GetModuleHandleW(w.c_str()));
}
// Never LoadLibraryW on a bare name: its search includes the current directory and PATH, where anyone may
// plant a DLL of that name. An absolute path loads that file (its own dependencies from its directory and
// the safe default directories). A bare name loads from the safe default directories (the application's
// directory, System32 where the AMD driver installs the runtime, AddDllDirectory directories), then from
// <root>\bin for each absolute HIP_PATH, ROCM_PATH and JITKC_ROCM_PATH. A relative path is refused.
void* load(const char* name)
{
    const std::wstring w = toWidePath(name);
    if(w.empty())
    {
        return nullptr;
    }
    constexpr DWORD BESIDE = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
    const std::filesystem::path p(w);
    if(p.is_absolute())
    {
        return reinterpret_cast<void*>(::LoadLibraryExW(w.c_str(), nullptr, BESIDE));
    }
    if(p.has_root_name() || p.has_root_directory() || p.has_parent_path())
    {
        ::SetLastError(ERROR_BAD_PATHNAME);
        return nullptr;
    }
    if(HMODULE h = ::LoadLibraryExW(w.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS))
    {
        return reinterpret_cast<void*>(h);
    }
    const DWORD notFound = ::GetLastError();
    for(const char* var : {"HIP_PATH", "ROCM_PATH", "JITKC_ROCM_PATH"})
    {
        const auto root = jitkc::getEnv(var);
        const std::wstring wroot = root ? toWidePath(root->c_str()) : std::wstring{};
        if(wroot.empty() || !std::filesystem::path(wroot).is_absolute())
        {
            continue;
        }
        const std::filesystem::path full = std::filesystem::path(wroot) / L"bin" / p;
        std::error_code ec;
        if(!std::filesystem::is_regular_file(full, ec))
        {
            continue;
        }
        if(HMODULE h = ::LoadLibraryExW(full.c_str(), nullptr, BESIDE))
        {
            return reinterpret_cast<void*>(h);
        }
    }
    ::SetLastError(notFound);
    return nullptr;
}
void* symbol(void* lib, const char* name)
{
    return reinterpret_cast<void*>(::GetProcAddress(static_cast<HMODULE>(lib), name));
}
std::string lastError()
{
    return "error " + std::to_string(static_cast<unsigned long>(::GetLastError()));
}
#else
const std::array<const char*, 3> NAMES = {"libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"};

// A host that links HIP already has it loaded: use that copy (RTLD_NOLOAD finds it without loading another).
void* findLoaded(const char* name)
{
    return ::dlopen(name, RTLD_NOW | RTLD_NOLOAD);
}
void* load(const char* name)
{
    return ::dlopen(name, RTLD_NOW | RTLD_LOCAL);
}
void* symbol(void* lib, const char* name)
{
    return ::dlsym(lib, name);
}
std::string lastError()
{
    const char* e = ::dlerror();
    return (e != nullptr) ? e : "not found";
}
#endif

Api gApi;
std::string gErr;

void loadOnce()
{
    std::vector<std::string> names;
    // JITKC_HIP_RUNTIME names the one library to use; otherwise the standard names, newest first.
    if(const auto env = jitkc::getSecureEnv("JITKC_HIP_RUNTIME"); env && !env->empty())
    {
        names.emplace_back(*env);
    }
    else
    {
        for(const char* n : NAMES)
        {
            names.emplace_back(n);
        }
    }
    void* lib = nullptr;
    std::string tried;
    for(const std::string& n : names)
    {
        lib = findLoaded(n.c_str());
        if(lib != nullptr)
        {
            gApi.library = n + " (already loaded)";
            break;
        }
    }
    for(size_t i = 0; (lib == nullptr) && i < names.size(); ++i)
    {
        lib = load(names[i].c_str());
        if(lib != nullptr)
        {
            gApi.library = names[i];
        }
        else
        {
            tried += (tried.empty() ? "" : "; ") + names[i] + ": " + lastError();
        }
    }
    if(lib == nullptr)
    {
        gErr = "the HIP runtime could not be loaded (" + tried
               + "); set JITKC_HIP_RUNTIME to its path";
        return;
    }
    bool ok = true;
    const auto get = [&](auto& fn, const char* name, bool required) {
        fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(symbol(lib, name));
        if(!fn && required)
        {
            ok = false;
            gErr += (gErr.empty() ? "" : ", ") + std::string(name);
        }
    };
    get(gApi.getDevice, "hipGetDevice", true);
    get(gApi.setDevice, "hipSetDevice", true);
    get(gApi.moduleLoadData, "hipModuleLoadData", true);
    get(gApi.moduleGetFunction, "hipModuleGetFunction", true);
    get(gApi.moduleLaunchKernel, "hipModuleLaunchKernel", true);
    get(gApi.getErrorString, "hipGetErrorString", true);
    get(gApi.streamIsCapturing, "hipStreamIsCapturing", false);
    if(!ok)
    {
        gErr = "the HIP runtime " + gApi.library + " lacks " + gErr;
    }
}

std::once_flag gOnce;

} // namespace

const Api* api(std::string& err)
{
    std::call_once(gOnce, loadOnce);
    if(!gErr.empty())
    {
        err = gErr;
        return nullptr;
    }
    return &gApi;
}

std::string describe(const Api& a, int code)
{
    const char* s = (a.getErrorString != nullptr) ? a.getErrorString(code) : nullptr;
    return std::string((s != nullptr) ? s : "HIP error") + " (" + std::to_string(code) + ")";
}

} // namespace jitkc::hip
