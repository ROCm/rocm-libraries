// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "CachePlacement.hpp"
#include "FileOps.hpp"

// Brings in <windows.h> under the NOMINMAX / WIN32_LEAN_AND_MEAN guard.
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>

#include <aclapi.h>
#include <algorithm>
#include <sddl.h>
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

bool startsWithIgnoreCase(const std::wstring& text, std::wstring_view prefix)
{
    if(text.size() < prefix.size())
    {
        return false;
    }
    for(size_t i = 0; i < prefix.size(); ++i)
    {
        const auto lhs = static_cast<wchar_t>(::towlower(text[i]));
        const auto rhs = static_cast<wchar_t>(::towlower(prefix[i]));
        if(lhs != rhs)
        {
            return false;
        }
    }
    return true;
}

/// True for \\server\share\... and \\?\UNC\server\share\...; false for local device paths
/// such as \\?\C:\... and \\.\...
bool isUncPath(const std::wstring& native)
{
    if(startsWithIgnoreCase(native, L"\\\\?\\UNC\\")
       || startsWithIgnoreCase(native, L"\\\\.\\UNC\\"))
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

    const std::wstring extended = file_ops::extendedPath(ancestor);
    // The volume path is never longer than the path it comes from, plus a trailing separator.
    std::vector<wchar_t> volume(std::max<size_t>(extended.size() + 2, MAX_PATH + 1), L'\0');
    if(GetVolumePathNameW(extended.c_str(), volume.data(), static_cast<DWORD>(volume.size())) == 0)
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

namespace
{

constexpr DWORD WRITE_LIKE_ACCESS_MASK = FILE_WRITE_DATA | FILE_APPEND_DATA | FILE_WRITE_EA
                                         | FILE_WRITE_ATTRIBUTES | FILE_DELETE_CHILD | DELETE
                                         | WRITE_DAC | WRITE_OWNER | GENERIC_WRITE | GENERIC_ALL;

struct ProcessSids
{
    std::vector<uint8_t> userBuffer;
    std::vector<uint8_t> ownerBuffer;
    PSID user = nullptr;
    PSID owner = nullptr;
};

std::optional<ProcessSids> queryProcessSids()
{
    HANDLE token = nullptr;
    if(!::OpenProcessToken(::GetCurrentProcess(), TOKEN_QUERY, &token))
    {
        return std::nullopt;
    }
    ProcessSids sids;
    DWORD needed = 0;
    ::GetTokenInformation(token, TokenUser, nullptr, 0, &needed);
    if(needed == 0)
    {
        ::CloseHandle(token);
        return std::nullopt;
    }
    sids.userBuffer.resize(needed);
    if(!::GetTokenInformation(token, TokenUser, sids.userBuffer.data(), needed, &needed))
    {
        ::CloseHandle(token);
        return std::nullopt;
    }
    sids.user = reinterpret_cast<TOKEN_USER*>(sids.userBuffer.data())->User.Sid;

    DWORD ownerNeeded = 0;
    ::GetTokenInformation(token, TokenOwner, nullptr, 0, &ownerNeeded);
    if(ownerNeeded != 0)
    {
        sids.ownerBuffer.resize(ownerNeeded);
        if(::GetTokenInformation(
               token, TokenOwner, sids.ownerBuffer.data(), ownerNeeded, &ownerNeeded))
        {
            sids.owner = reinterpret_cast<TOKEN_OWNER*>(sids.ownerBuffer.data())->Owner;
        }
    }
    ::CloseHandle(token);
    return sids;
}

bool isTrustedWriterSid(PSID sid, const ProcessSids& processSids)
{
    if(sid == nullptr || !::IsValidSid(sid))
    {
        return false;
    }
    if(::EqualSid(sid, processSids.user)
       || (processSids.owner != nullptr && ::EqualSid(sid, processSids.owner)))
    {
        return true;
    }
    return ::IsWellKnownSid(sid, WinLocalSystemSid) != FALSE
           || ::IsWellKnownSid(sid, WinBuiltinAdministratorsSid) != FALSE;
}

} // namespace

DirectoryState checkRelocatedDirectory(const std::filesystem::path& path)
{
    const auto leaf = detail::leafOf(path);
    const auto extended = file_ops::extendedPath(leaf);
    HANDLE handle = ::CreateFileW(extended.c_str(),
                                  READ_CONTROL | FILE_READ_ATTRIBUTES,
                                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                  nullptr,
                                  OPEN_EXISTING,
                                  FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
                                  nullptr);
    if(handle == INVALID_HANDLE_VALUE)
    {
        const DWORD error = ::GetLastError();
        if(error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND)
        {
            return DirectoryState::MISSING;
        }
        if(error == ERROR_ACCESS_DENIED)
        {
            return DirectoryState::NOT_PRIVATE;
        }
        return DirectoryState::FAILED;
    }

    BY_HANDLE_FILE_INFORMATION fileInfo{};
    if(!::GetFileInformationByHandle(handle, &fileInfo))
    {
        ::CloseHandle(handle);
        return DirectoryState::FAILED;
    }
    if((fileInfo.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0)
    {
        ::CloseHandle(handle);
        return DirectoryState::NOT_A_DIRECTORY;
    }
    if((fileInfo.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0)
    {
        FILE_ATTRIBUTE_TAG_INFO tagInfo{};
        if(!::GetFileInformationByHandleEx(handle, FileAttributeTagInfo, &tagInfo, sizeof(tagInfo))
           || IsReparseTagNameSurrogate(tagInfo.ReparseTag) != FALSE)
        {
            ::CloseHandle(handle);
            return DirectoryState::NOT_A_DIRECTORY;
        }
    }

    const auto processSids = queryProcessSids();
    if(!processSids)
    {
        ::CloseHandle(handle);
        return DirectoryState::FAILED;
    }

    PSID ownerSid = nullptr;
    PACL dacl = nullptr;
    PSECURITY_DESCRIPTOR descriptor = nullptr;
    const DWORD secStatus
        = ::GetSecurityInfo(handle,
                            SE_FILE_OBJECT,
                            OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
                            &ownerSid,
                            nullptr,
                            &dacl,
                            nullptr,
                            &descriptor);
    ::CloseHandle(handle);
    if(secStatus != ERROR_SUCCESS)
    {
        return DirectoryState::FAILED;
    }

    DirectoryState state = DirectoryState::DIRECTORY;
    const bool ownedByTrusted = isTrustedWriterSid(ownerSid, *processSids);
    // A null DACL grants everyone full access.
    if(!ownedByTrusted || dacl == nullptr)
    {
        state = DirectoryState::NOT_PRIVATE;
    }
    else
    {
        ACL_SIZE_INFORMATION aclInfo{};
        if(!::GetAclInformation(dacl, &aclInfo, sizeof(aclInfo), AclSizeInformation))
        {
            state = DirectoryState::FAILED;
        }
        else
        {
            for(DWORD i = 0; i < aclInfo.AceCount; ++i)
            {
                void* rawAce = nullptr;
                if(!::GetAce(dacl, i, &rawAce))
                {
                    state = DirectoryState::FAILED;
                    break;
                }
                const auto* header = static_cast<const ACE_HEADER*>(rawAce);
                if(header->AceType == ACCESS_ALLOWED_ACE_TYPE)
                {
                    const auto* allowed = static_cast<const ACCESS_ALLOWED_ACE*>(rawAce);
                    PSID aceSid = const_cast<DWORD*>(&allowed->SidStart);
                    if((header->AceFlags & INHERIT_ONLY_ACE) != 0 && aceSid != nullptr
                       && ::IsValidSid(aceSid)
                       && ::IsWellKnownSid(aceSid, WinCreatorOwnerSid) != FALSE)
                    {
                        continue;
                    }
                    if((allowed->Mask & WRITE_LIKE_ACCESS_MASK) != 0
                       && !isTrustedWriterSid(aceSid, *processSids))
                    {
                        state = DirectoryState::NOT_PRIVATE;
                        break;
                    }
                }
                else if(header->AceType == ACCESS_ALLOWED_OBJECT_ACE_TYPE
                        || header->AceType == ACCESS_ALLOWED_CALLBACK_ACE_TYPE
                        || header->AceType == ACCESS_ALLOWED_CALLBACK_OBJECT_ACE_TYPE)
                {
                    state = DirectoryState::NOT_PRIVATE;
                    break;
                }
            }
        }
    }
    if(descriptor != nullptr)
    {
        ::LocalFree(descriptor);
    }
    return state;
}

DirectoryState createRelocatedDirectory(const std::filesystem::path& path)
{
    const auto leaf = detail::leafOf(path);
    const auto parent = leaf.parent_path();
    if(!parent.empty())
    {
        std::error_code ignored;
        std::filesystem::create_directories(file_ops::filesystemPath(parent), ignored);
    }

    const auto processSids = queryProcessSids();
    if(processSids)
    {
        const DWORD aclBytes
            = static_cast<DWORD>(sizeof(ACL) + sizeof(ACCESS_ALLOWED_ACE) - sizeof(DWORD)
                                 + ::GetLengthSid(processSids->user));
        std::vector<uint8_t> aclBuffer(aclBytes, 0);
        auto* acl = reinterpret_cast<PACL>(aclBuffer.data());
        SECURITY_DESCRIPTOR sd{};
        if(::InitializeAcl(acl, aclBytes, ACL_REVISION)
           && ::AddAccessAllowedAceEx(acl,
                                      ACL_REVISION,
                                      OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE,
                                      FILE_ALL_ACCESS,
                                      processSids->user)
           && ::InitializeSecurityDescriptor(&sd, SECURITY_DESCRIPTOR_REVISION)
           && ::SetSecurityDescriptorOwner(&sd, processSids->user, FALSE)
           && ::SetSecurityDescriptorDacl(&sd, TRUE, acl, FALSE)
           && ::SetSecurityDescriptorControl(&sd, SE_DACL_PROTECTED, SE_DACL_PROTECTED))
        {
            SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), &sd, FALSE};
            const auto extended = file_ops::extendedPath(leaf);
            ::CreateDirectoryW(extended.c_str(), &sa);
        }
    }
    return checkRelocatedDirectory(leaf);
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
    const auto sids = queryProcessSids();
    if(sids)
    {
        LPWSTR sidText = nullptr;
        if(::ConvertSidToStringSidW(sids->user, &sidText))
        {
            std::filesystem::path name(std::wstring(L"hipdnn-") + sidText);
            ::LocalFree(sidText);
            return name;
        }
    }
    return "hipdnn";
}

} // namespace detail

} // namespace hipdnn_backend::cache
