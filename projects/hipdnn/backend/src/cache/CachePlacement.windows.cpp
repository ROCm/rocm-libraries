// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "CachePlacement.hpp"

// Brings in <windows.h> under the NOMINMAX / WIN32_LEAN_AND_MEAN guard.
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>

#include <algorithm>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hipdnn_backend::cache
{

namespace
{

bool startsWith(const std::wstring& text, std::wstring_view prefix)
{
    return text.size() >= prefix.size() && text.compare(0, prefix.size(), prefix) == 0;
}

/// True for \\server\share\... and \\?\UNC\server\share\...; false for local device paths
/// such as \\?\C:\... and \\.\...
bool isUncPath(const std::wstring& native)
{
    if(startsWith(native, L"\\\\?\\UNC\\"))
    {
        return true;
    }
    if(startsWith(native, L"\\\\?\\") || startsWith(native, L"\\\\.\\"))
    {
        return false;
    }
    return startsWith(native, L"\\\\");
}

} // namespace

FilesystemKind classifyFilesystem(const std::filesystem::path& path)
{
    auto ancestor = detail::nearestExistingAncestor(path);
    const std::wstring native = ancestor.make_preferred().native();
    if(isUncPath(native))
    {
        return FilesystemKind::SHARED;
    }

    // The volume path is never longer than the path it comes from, plus a trailing separator.
    std::vector<wchar_t> volume(std::max<size_t>(native.size() + 2, MAX_PATH + 1), L'\0');
    if(GetVolumePathNameW(native.c_str(), volume.data(), static_cast<DWORD>(volume.size())) == 0)
    {
        return FilesystemKind::SHARED;
    }
    const std::wstring volumeRoot(volume.data());
    if(isUncPath(volumeRoot))
    {
        return FilesystemKind::SHARED;
    }

    switch(GetDriveTypeW(volumeRoot.c_str()))
    {
    case DRIVE_FIXED:
        return FilesystemKind::LOCAL;
    case DRIVE_RAMDISK:
        return FilesystemKind::RAM;
    default:
        // DRIVE_REMOTE, DRIVE_REMOVABLE, DRIVE_CDROM, DRIVE_UNKNOWN, DRIVE_NO_ROOT_DIR.
        return FilesystemKind::SHARED;
    }
}

PlacementInputs placementInputsFromEnvironment(std::filesystem::path configuredRoot,
                                               bool explicitRoot)
{
    namespace utilities = hipdnn_data_sdk::utilities;

    PlacementInputs inputs;
    inputs.configuredRoot = std::move(configuredRoot);
    inputs.explicitRoot = explicitRoot;
    inputs.keepSharedL1 = detail::isTruthy(utilities::getSecureEnv("HIPDNN_CACHE_SHARED_L1"));

    // Read the path as UTF-16 and store it as UTF-8, which resolvePlacement() converts back.
    auto temp = utilities::getSecureEnvW(L"TEMP");
    if(temp.empty())
    {
        std::vector<wchar_t> buffer(MAX_PATH + 2, L'\0');
        const DWORD length = GetTempPathW(static_cast<DWORD>(buffer.size()), buffer.data());
        if(length > 0 && length < buffer.size())
        {
            temp.assign(buffer.data(), length);
        }
    }
    inputs.tmpDir = std::filesystem::path(temp).u8string();
    inputs.secureExecution = utilities::isSecureExecution();
    return inputs;
}

namespace detail
{

std::filesystem::path relocatedDirectoryName()
{
    return "hipdnn";
}

} // namespace detail

} // namespace hipdnn_backend::cache
