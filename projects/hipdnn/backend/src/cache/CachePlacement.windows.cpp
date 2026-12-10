// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "CachePlacement.hpp"

// Brings in <windows.h> under the NOMINMAX / WIN32_LEAN_AND_MEAN guard.
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>

#include <algorithm>
#include <string>
#include <string_view>
#include <system_error>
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
    // A UNC path is shared whatever exists below it. Judging the name before looking for an
    // existing ancestor keeps an unreachable server from costing a network timeout per
    // ancestor; absolute() only rewrites the name.
    std::error_code error;
    auto absolute = std::filesystem::absolute(path, error);
    if(!error && isUncPath(absolute.make_preferred().native()))
    {
        return FilesystemKind::SHARED;
    }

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

// No owner or ACL check on Windows: the relocated root is %TEMP%\hipdnn, and %TEMP% defaults
// to %LOCALAPPDATA%\Temp in the user's profile, whose ACL lets only the user, SYSTEM and
// Administrators create entries. Another unprivileged user cannot pre-create the directory
// there, unlike in the shared /tmp on Linux. A TEMP pointed at a shared directory is the
// administrator's choice. Junctions and symlinks are still refused (§9.2, §9.3).
DirectoryState checkRelocatedDirectory(const std::filesystem::path& path)
{
    return checkDirectory(path, false);
}

DirectoryState createRelocatedDirectory(const std::filesystem::path& path)
{
    return createCacheDirectory(path, false);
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
    // GetTempPathW is not used: in a long-path-aware process it never returns when TMP or TEMP
    // names a path longer than MAX_PATH, and with TEMP set to an empty value it reports a
    // one-character path that holds only a terminator. Its last fallbacks, the profile and
    // Windows directories, are no place for a cache either.
    auto temp = utilities::getSecureEnvW(L"TEMP");
    if(temp.empty())
    {
        temp = utilities::getSecureEnvW(L"TMP");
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
