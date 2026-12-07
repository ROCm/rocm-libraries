// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/CodeIdentity.hpp"

// Brings in <windows.h> under the NOMINMAX / WIN32_LEAN_AND_MEAN guard.
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>

// EnumProcessModules; <windows.h> must come first.
#include <psapi.h>

#include <algorithm>
#include <cwctype>
#include <string>
#include <string_view>
#include <system_error>

namespace hipdnn_backend::cache
{

namespace
{

namespace fs = std::filesystem;

std::wstring lowered(std::wstring text)
{
    std::transform(text.begin(), text.end(), text.begin(), [](wchar_t c) {
        return static_cast<wchar_t>(std::towlower(c));
    });
    return text;
}

/// The path of every module loaded in this process.
std::vector<fs::path> loadedModules()
{
    std::vector<HMODULE> modules(256);
    DWORD needed = 0;
    while(true)
    {
        const auto bytes = static_cast<DWORD>(modules.size() * sizeof(HMODULE));
        if(EnumProcessModules(GetCurrentProcess(), modules.data(), bytes, &needed) == FALSE)
        {
            return {};
        }
        if(needed <= bytes)
        {
            break;
        }
        modules.resize(needed / sizeof(HMODULE));
    }
    std::vector<fs::path> paths;
    for(size_t i = 0; i < needed / sizeof(HMODULE); ++i)
    {
        std::wstring name(32768, L'\0');
        const auto length
            = GetModuleFileNameW(modules[i], name.data(), static_cast<DWORD>(name.size()));
        if(length > 0 && length < name.size())
        {
            name.resize(length);
            paths.emplace_back(name);
        }
    }
    return paths;
}

/// True for "<stem>*.dll" where what follows the stem is a version, not another name:
/// "hiprtc0701.dll" matches "hiprtc", "hiprtc-builtins0701.dll" does not.
bool isLibrary(const fs::path& path, std::wstring_view stem)
{
    const auto name = lowered(path.filename().wstring());
    if(name.size() < stem.size() + 4 || name.compare(0, stem.size(), stem) != 0
       || name.compare(name.size() - 4, 4, L".dll") != 0)
    {
        return false;
    }
    const auto rest = name.substr(stem.size(), name.size() - stem.size() - 4);
    return std::all_of(
        rest.begin(), rest.end(), [](wchar_t c) { return std::iswdigit(c) || c == L'_'; });
}

std::optional<fs::path> canonicalOf(const fs::path& path)
{
    std::error_code error;
    auto canonical = fs::canonical(path, error);
    if(error)
    {
        return std::nullopt;
    }
    return canonical;
}

std::optional<fs::path> findLoaded(const std::vector<fs::path>& modules, std::wstring_view stem)
{
    for(const auto& module : modules)
    {
        if(isLibrary(module, stem))
        {
            return canonicalOf(module);
        }
    }
    return std::nullopt;
}

/// The library named for @p stem in @p directory; the last by name if there are several.
std::optional<fs::path> findBeside(const fs::path& directory, std::wstring_view stem)
{
    std::optional<fs::path> best;
    std::error_code error;
    for(fs::directory_iterator it(directory, error), end; !error && it != end; it.increment(error))
    {
        if(isLibrary(it->path(), stem) && (!best || it->path().filename() > best->filename()))
        {
            best = it->path();
        }
    }
    if(!best)
    {
        return std::nullopt;
    }
    return canonicalOf(*best);
}

} // namespace

std::optional<FileStamp> stampOf(const fs::path& file)
{
    const HANDLE handle = CreateFileW(file.c_str(),
                                      FILE_READ_ATTRIBUTES,
                                      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                      nullptr,
                                      OPEN_EXISTING,
                                      FILE_FLAG_BACKUP_SEMANTICS,
                                      nullptr);
    if(handle == INVALID_HANDLE_VALUE)
    {
        return std::nullopt;
    }
    BY_HANDLE_FILE_INFORMATION info{};
    const bool ok = GetFileInformationByHandle(handle, &info) != FALSE;
    CloseHandle(handle);
    if(!ok)
    {
        return std::nullopt;
    }
    FileStamp stamp;
    stamp.device = info.dwVolumeSerialNumber;
    stamp.inode = (static_cast<uint64_t>(info.nFileIndexHigh) << 32U) | info.nFileIndexLow;
    stamp.size = (static_cast<uint64_t>(info.nFileSizeHigh) << 32U) | info.nFileSizeLow;
    // 100-nanosecond intervals since 1601.
    const auto ticks = (static_cast<uint64_t>(info.ftLastWriteTime.dwHighDateTime) << 32U)
                       | info.ftLastWriteTime.dwLowDateTime;
    stamp.modifiedNanoseconds = static_cast<int64_t>(ticks) * 100;
    return stamp;
}

std::optional<std::vector<fs::path>> compilerFiles()
{
    try
    {
        const auto modules = loadedModules();
        const auto hip = findLoaded(modules, L"amdhip64");
        if(!hip)
        {
            return std::nullopt;
        }
        const auto directory = hip->parent_path();

        std::vector<fs::path> files;
        for(const std::wstring_view stem : {L"amd_comgr", L"hiprtc", L"hiprtc-builtins"})
        {
            auto library = findLoaded(modules, stem);
            if(!library)
            {
                library = findBeside(directory, stem);
            }
            if(!library)
            {
                return std::nullopt;
            }
            files.push_back(std::move(*library));
        }

        std::vector<fs::path> bitcode;
        std::error_code error;
        const auto bitcodeDirectory = directory.parent_path() / "amdgcn" / "bitcode";
        for(fs::directory_iterator it(bitcodeDirectory, error), end; !error && it != end;
            it.increment(error))
        {
            if(it->path().extension() == L".bc")
            {
                bitcode.push_back(it->path());
            }
        }
        std::sort(bitcode.begin(), bitcode.end());
        files.insert(files.end(), bitcode.begin(), bitcode.end());
        return files;
    }
    catch(...)
    {
        return std::nullopt;
    }
}

} // namespace hipdnn_backend::cache
