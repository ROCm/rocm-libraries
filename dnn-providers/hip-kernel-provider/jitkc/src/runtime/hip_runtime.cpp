// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "runtime/hip_runtime.h"
#include "core/env.h"
#include "core/secure_env.h"

#include <array>
#include <cstdlib>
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
void* load(const char* name)
{
    const std::wstring w = toWidePath(name);
    return w.empty() ? nullptr : reinterpret_cast<void*>(::LoadLibraryW(w.c_str()));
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
