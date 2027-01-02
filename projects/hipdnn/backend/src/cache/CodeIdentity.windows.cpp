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
    stamp.modifiedNanoseconds = ticks * 100ULL;
    return stamp;
}

std::optional<CompilerInputs>
    compilerFiles(const std::vector<std::filesystem::path>& loadedLibraries)
{
    try
    {
        const auto hip = findLoaded(loadedLibraries, L"amdhip64");
        if(!hip)
        {
            return std::nullopt;
        }
        std::vector<fs::path> candidateDirs;
        const auto addCandidateDir = [&candidateDirs](const fs::path& dir) {
            if(!dir.empty()
               && std::find(candidateDirs.begin(), candidateDirs.end(), dir) == candidateDirs.end())
            {
                candidateDirs.push_back(dir);
            }
        };
        if(const auto loadedHiprtc = findLoaded(loadedLibraries, L"hiprtc"))
        {
            addCandidateDir(loadedHiprtc->parent_path());
        }
        if(const auto loadedComgr = findLoaded(loadedLibraries, L"amd_comgr"))
        {
            addCandidateDir(loadedComgr->parent_path());
        }
        addCandidateDir(hip->parent_path());
        for(const wchar_t* sdkVar : {L"ROCM_PATH", L"HIP_PATH"})
        {
            const auto sdkRoot = hipdnn_data_sdk::utilities::getSecureEnvW(sdkVar);
            if(!sdkRoot.empty())
            {
                addCandidateDir(fs::path(sdkRoot) / L"bin");
            }
        }

        CompilerInputs inputs;
        for(const std::wstring_view stem : {L"amd_comgr", L"hiprtc", L"hiprtc-builtins"})
        {
            auto library = findLoaded(loadedLibraries, stem);
            for(const auto& dir : candidateDirs)
            {
                if(library)
                {
                    break;
                }
                library = findBeside(dir, stem);
            }
            if(!library)
            {
                return std::nullopt;
            }
            addCandidateDir(library->parent_path());
            // The stems are ASCII, so they are also the logical names (RFC 0026 §7.1).
            inputs.libraries.push_back(
                {fs::path(std::wstring(stem)).string(), std::move(*library)});
        }

        std::vector<fs::path> bitcodeSearchOrder;
        for(size_t idx = 0; idx < 2 && idx < inputs.libraries.size(); ++idx)
        {
            const auto dir = inputs.libraries[idx].path.parent_path();
            if(std::find(bitcodeSearchOrder.begin(), bitcodeSearchOrder.end(), dir)
               == bitcodeSearchOrder.end())
            {
                bitcodeSearchOrder.push_back(dir);
            }
        }
        for(const auto& dir : candidateDirs)
        {
            if(std::find(bitcodeSearchOrder.begin(), bitcodeSearchOrder.end(), dir)
               == bitcodeSearchOrder.end())
            {
                bitcodeSearchOrder.push_back(dir);
            }
        }
        std::optional<DeviceBitcode> chosenBitcode;
        for(const auto& dir : bitcodeSearchOrder)
        {
            auto bitcode = findDeviceBitcode(dir);
            if(!bitcode)
            {
                return std::nullopt;
            }
            if(!chosenBitcode || chosenBitcode->source == "none")
            {
                chosenBitcode = std::move(bitcode);
            }
            if(chosenBitcode && chosenBitcode->source != "none")
            {
                break;
            }
        }
        inputs.bitcode = chosenBitcode ? std::move(*chosenBitcode) : DeviceBitcode{};
        return inputs;
    }
    catch(...)
    {
        return std::nullopt;
    }
}

std::optional<CompilerInputs> compilerFiles()
{
    try
    {
        return compilerFiles(loadedModules());
    }
    catch(...)
    {
        return std::nullopt;
    }
}

} // namespace hipdnn_backend::cache
