// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <miopen/plugin_library.hpp>

#include <miopen/logger.hpp>
#include <miopen/miopen.h>

#ifdef _WIN32
// clang-format off
#include <windows.h>
// clang-format on
#else
#include <dlfcn.h>
#endif

namespace miopen {
namespace plugin_library {

std::string StripDeviceSuffix(const std::string& device_name)
{
    return device_name.substr(0, device_name.find(':'));
}

fs::path GetOwningModuleDirectory()
{
#ifdef _WIN32
    HMODULE hmod = nullptr;
    if(GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                              GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          reinterpret_cast<LPCWSTR>(miopenCreate),
                          &hmod) != 0)
    {
        // Windows paths top out at 32767 wide characters even with long-path support, so the
        // buffer never needs to grow past that. Capping it keeps a misbehaving
        // GetModuleFileNameW (one that keeps reporting "buffer too small") from looping until
        // the allocation fails, at the cost of giving up on a path that cannot exist.
        constexpr size_t max_module_path = 32768;
        std::wstring module_path(MAX_PATH, L'\0');
        while(true)
        {
            const auto len = GetModuleFileNameW(
                hmod, module_path.data(), static_cast<DWORD>(module_path.size()));
            if(len == 0)
                break;
            if(len < module_path.size())
            {
                module_path.resize(len);
                return miopen::weakly_canonical(fs::path{module_path}).parent_path();
            }
            if(module_path.size() >= max_module_path)
            {
                MIOPEN_LOG_W("Module path exceeds " << max_module_path << " characters");
                break;
            }
            // Not std::min: this TU pulls in windows.h without NOMINMAX, so its min() macro
            // breaks the std:: call.
            const auto grown = module_path.size() * 2;
            module_path.resize(grown < max_module_path ? grown : max_module_path);
        }
    }
#else
    Dl_info info;
    if(dladdr(reinterpret_cast<void*>(miopenCreate), &info) != 0 && info.dli_fname != nullptr &&
       info.dli_fname[0] != '\0')
    {
        return miopen::weakly_canonical(fs::path{info.dli_fname}).parent_path();
    }
#endif
    return {};
}

void* Open(const fs::path& library_path)
{
    MIOPEN_LOG_I("Loading dynamic library: " << library_path.string());
#ifdef _WIN32
    const auto native_path = library_path.wstring();
    return static_cast<void*>(LoadLibraryW(native_path.c_str()));
#else
    // Keep symbols local to avoid accidental global symbol collisions; RTLD_NODELETE keeps the
    // library mapped after dlclose.
    constexpr int flags    = RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE;
    const auto native_path = library_path.string();
    return dlopen(native_path.c_str(), flags);
#endif
}

void* OpenFromSearchPath(const fs::path& filename, const std::string& env_dir)
{
    if(!env_dir.empty())
    {
        const auto full_path = fs::path{env_dir} / filename;
        if(void* handle = Open(full_path); handle != nullptr)
        {
            MIOPEN_LOG_I2("Loaded " << full_path.string() << " from the environment's path");
            return handle;
        }
    }

    if(const auto lib_dir = GetOwningModuleDirectory(); !lib_dir.empty())
    {
        const auto full_path = lib_dir / filename;
        if(void* handle = Open(full_path); handle != nullptr)
        {
            MIOPEN_LOG_I2("Loaded " << full_path.string() << " from MIOpen's directory");
            return handle;
        }
    }

    void* handle = Open(filename);
    if(handle != nullptr)
        MIOPEN_LOG_I2("Loaded " << filename.string() << " from the default search path");
    return handle;
}

void Close(void* handle)
{
#ifdef _WIN32
    FreeLibrary(static_cast<HMODULE>(handle));
#else
    // RTLD_NODELETE keeps the library mapped, so dlclose only decrements the
    // reference count without unmapping.
    dlclose(handle);
#endif
}

std::string GetLastError()
{
#ifdef _WIN32
    const DWORD err = ::GetLastError();
    char* msg       = nullptr;
    FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
                       FORMAT_MESSAGE_IGNORE_INSERTS,
                   nullptr,
                   err,
                   0,
                   reinterpret_cast<LPSTR>(&msg),
                   0,
                   nullptr);
    std::string result = msg ? msg : "unknown error";
    LocalFree(msg);
    return result;
#else
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    const char* err = dlerror();
    return err != nullptr ? err : "unknown error";
#endif
}

void* Resolve(void* handle, const char* symbol_name)
{
    if(handle == nullptr)
        return nullptr;
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), symbol_name));
#else
    dlerror();                         // NOLINT(concurrency-mt-unsafe)
    return dlsym(handle, symbol_name); // NOLINT(concurrency-mt-unsafe)
#endif
}

} // namespace plugin_library
} // namespace miopen
