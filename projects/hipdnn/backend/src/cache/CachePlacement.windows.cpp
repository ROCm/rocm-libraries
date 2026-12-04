// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "CachePlacement.hpp"

// Brings in <windows.h> under the NOMINMAX / WIN32_LEAN_AND_MEAN guard.
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/Sha256.hpp>

// Security APIs (Advapi32); <windows.h> must come first.
#include <aclapi.h>
#include <sddl.h>

#include <algorithm>
#include <array>
#include <memory>
#include <optional>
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

/// The leaf a directory operation acts on: "a\b\" names "a\b".
std::filesystem::path leafOf(const std::filesystem::path& path)
{
    return path.has_filename() ? path : path.parent_path();
}

/// Owns one kernel handle.
class UniqueHandle
{
public:
    explicit UniqueHandle(HANDLE handle)
        : _handle(handle)
    {
    }
    ~UniqueHandle()
    {
        if(valid())
        {
            CloseHandle(_handle);
        }
    }
    UniqueHandle(const UniqueHandle&) = delete;
    UniqueHandle& operator=(const UniqueHandle&) = delete;
    UniqueHandle(UniqueHandle&&) = delete;
    UniqueHandle& operator=(UniqueHandle&&) = delete;

    bool valid() const
    {
        return _handle != nullptr && _handle != INVALID_HANDLE_VALUE;
    }
    HANDLE get() const
    {
        return _handle;
    }

private:
    HANDLE _handle;
};

/// Frees memory the security APIs return with LocalAlloc.
struct LocalFreeDeleter
{
    void operator()(void* memory) const
    {
        LocalFree(memory);
    }
};

template <typename T>
using LocalPtr = std::unique_ptr<T, LocalFreeDeleter>;

/// A security descriptor's owner and DACL; both point into the owned descriptor.
struct SecurityInfo
{
    LocalPtr<void> descriptor;
    PSID owner = nullptr;
    PACL dacl = nullptr;
};

std::vector<BYTE> wellKnownSid(WELL_KNOWN_SID_TYPE type)
{
    std::vector<BYTE> sid(SECURITY_MAX_SID_SIZE);
    auto size = static_cast<DWORD>(sid.size());
    if(CreateWellKnownSid(type, nullptr, sid.data(), &size) == FALSE)
    {
        return {};
    }
    sid.resize(size);
    return sid;
}

/// The user of the process token, which owns what this process creates.
std::vector<BYTE> processUserSid()
{
    HANDLE rawToken = nullptr;
    if(OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &rawToken) == FALSE)
    {
        return {};
    }
    const UniqueHandle token(rawToken);

    DWORD size = 0;
    GetTokenInformation(token.get(), TokenUser, nullptr, 0, &size);
    if(size == 0)
    {
        return {};
    }
    // operator new alignment covers TOKEN_USER.
    std::vector<BYTE> buffer(size);
    if(GetTokenInformation(token.get(), TokenUser, buffer.data(), size, &size) == FALSE)
    {
        return {};
    }
    const auto* tokenUser = reinterpret_cast<const TOKEN_USER*>(buffer.data());
    const PSID sid = tokenUser->User.Sid;
    if(IsValidSid(sid) == FALSE)
    {
        return {};
    }
    const DWORD length = GetLengthSid(sid);
    std::vector<BYTE> copy(length);
    if(CopySid(length, copy.data(), sid) == FALSE)
    {
        return {};
    }
    return copy;
}

/// The SIDs the trust policy names. Built once; read-only afterwards.
struct Identity
{
    std::vector<BYTE> user;
    std::vector<BYTE> system; // S-1-5-18
    std::vector<BYTE> administrators; // S-1-5-32-544
    std::vector<BYTE> creatorOwner; // S-1-3-0, an inheritable placeholder for the creator
    std::vector<BYTE> ownerRights; // S-1-3-4, the current owner

    bool valid() const
    {
        return !user.empty() && !system.empty() && !administrators.empty() && !creatorOwner.empty()
               && !ownerRights.empty();
    }
};

Identity& identity()
{
    static Identity s_identity = [] {
        Identity built;
        built.user = processUserSid();
        built.system = wellKnownSid(WinLocalSystemSid);
        built.administrators = wellKnownSid(WinBuiltinAdministratorsSid);
        built.creatorOwner = wellKnownSid(WinCreatorOwnerSid);
        built.ownerRights = wellKnownSid(WinCreatorOwnerRightsSid);
        return built;
    }();
    return s_identity;
}

bool sidIs(PSID sid, std::vector<BYTE>& expected)
{
    return EqualSid(sid, expected.data()) != FALSE;
}

/// The owner may be the user, or the system principals an elevated process assigns.
bool isTrustedOwner(PSID owner)
{
    auto& id = identity();
    return owner != nullptr && IsValidSid(owner) != FALSE
           && (sidIs(owner, id.user) || sidIs(owner, id.system) || sidIs(owner, id.administrators));
}

/// Trustees that may hold write access without making the directory LOOSE.
bool mayWrite(PSID trustee)
{
    auto& id = identity();
    return IsValidSid(trustee) != FALSE
           && (sidIs(trustee, id.user) || sidIs(trustee, id.system)
               || sidIs(trustee, id.administrators) || sidIs(trustee, id.creatorOwner)
               || sidIs(trustee, id.ownerRights));
}

/// Rights that let a trustee change, add, remove or re-permission cache content.
constexpr auto WRITE_RIGHTS
    = static_cast<ACCESS_MASK>(FILE_WRITE_DATA | FILE_APPEND_DATA | FILE_DELETE_CHILD | DELETE
                               | WRITE_DAC | WRITE_OWNER | GENERIC_WRITE | GENERIC_ALL);

/// Judges a DACL. Inherit-only ACEs count too: they decide who can write the entries created
/// inside. Deny and audit ACEs only narrow access and are ignored.
DirectoryTrust trustOfDacl(PACL dacl)
{
    if(dacl == nullptr)
    {
        // A NULL DACL grants everyone full control.
        return DirectoryTrust::LOOSE;
    }
    ACL_SIZE_INFORMATION sizeInfo{};
    if(GetAclInformation(dacl, &sizeInfo, static_cast<DWORD>(sizeof(sizeInfo)), AclSizeInformation)
       == FALSE)
    {
        return DirectoryTrust::FAILED;
    }
    for(DWORD index = 0; index < sizeInfo.AceCount; ++index)
    {
        void* ace = nullptr;
        if(GetAce(dacl, index, &ace) == FALSE)
        {
            return DirectoryTrust::FAILED;
        }
        const auto* header = static_cast<const ACE_HEADER*>(ace);
        switch(header->AceType)
        {
        case ACCESS_ALLOWED_ACE_TYPE:
        case ACCESS_ALLOWED_CALLBACK_ACE_TYPE:
        {
            // Both types are laid out as Header, Mask, SidStart.
            auto* allowed = static_cast<ACCESS_ALLOWED_ACE*>(ace);
            if((allowed->Mask & WRITE_RIGHTS) != 0 && !mayWrite(&allowed->SidStart))
            {
                return DirectoryTrust::LOOSE;
            }
            break;
        }
        case ACCESS_ALLOWED_OBJECT_ACE_TYPE:
        case ACCESS_ALLOWED_CALLBACK_OBJECT_ACE_TYPE:
        {
            // The trustee follows optional GUIDs; judge on the mask alone.
            const auto* allowed = static_cast<const ACCESS_ALLOWED_OBJECT_ACE*>(ace);
            if((allowed->Mask & WRITE_RIGHTS) != 0)
            {
                return DirectoryTrust::LOOSE;
            }
            break;
        }
        default:
            break;
        }
    }
    return DirectoryTrust::PRIVATE;
}

/// Opens @p leaf for metadata and security access; a reparse point is opened itself, not
/// followed, unless @p allowSymlink. Sets @p error from GetLastError on failure.
UniqueHandle
    openDirectory(const std::filesystem::path& leaf, DWORD access, bool allowSymlink, DWORD& error)
{
    DWORD flags = FILE_FLAG_BACKUP_SEMANTICS;
    if(!allowSymlink)
    {
        flags |= FILE_FLAG_OPEN_REPARSE_POINT;
    }
    const HANDLE handle = CreateFileW(leaf.c_str(),
                                      access,
                                      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                      nullptr,
                                      OPEN_EXISTING,
                                      flags,
                                      nullptr);
    error = handle == INVALID_HANDLE_VALUE ? GetLastError() : ERROR_SUCCESS;
    return UniqueHandle(handle);
}

DirectoryTrust trustOfOpenError(DWORD error)
{
    switch(error)
    {
    case ERROR_FILE_NOT_FOUND:
    case ERROR_PATH_NOT_FOUND:
        return DirectoryTrust::MISSING;
    case ERROR_DIRECTORY:
    case ERROR_CANT_RESOLVE_FILENAME:
        return DirectoryTrust::NOT_A_DIRECTORY;
    default:
        return DirectoryTrust::FAILED;
    }
}

/// Nothing if the handle is a directory (and not a reparse point unless @p allowSymlink);
/// otherwise why not.
std::optional<DirectoryTrust> directoryProblem(HANDLE handle, bool allowSymlink)
{
    BY_HANDLE_FILE_INFORMATION info{};
    if(GetFileInformationByHandle(handle, &info) == FALSE)
    {
        return DirectoryTrust::FAILED;
    }
    if(!allowSymlink && (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0)
    {
        return DirectoryTrust::NOT_A_DIRECTORY;
    }
    if((info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0)
    {
        return DirectoryTrust::NOT_A_DIRECTORY;
    }
    return std::nullopt;
}

std::optional<SecurityInfo> securityOf(HANDLE handle, SECURITY_INFORMATION what)
{
    SecurityInfo info;
    PSECURITY_DESCRIPTOR descriptor = nullptr;
    const auto status = GetSecurityInfo(
        handle, SE_FILE_OBJECT, what, &info.owner, nullptr, &info.dacl, nullptr, &descriptor);
    info.descriptor.reset(descriptor);
    if(status != ERROR_SUCCESS)
    {
        return std::nullopt;
    }
    return std::optional<SecurityInfo>(std::move(info));
}

/// An ACL granting full control, inherited by everything below, to the user, LocalSystem and
/// Administrators only. Empty on failure. Held as DWORDs for the ACL's alignment.
std::vector<DWORD> privateAcl()
{
    auto& id = identity();
    if(!id.valid())
    {
        return {};
    }
    const std::array<PSID, 3> trustees
        = {id.user.data(), id.system.data(), id.administrators.data()};
    auto size = static_cast<DWORD>(sizeof(ACL));
    for(auto* trustee : trustees)
    {
        size += static_cast<DWORD>(sizeof(ACCESS_ALLOWED_ACE) - sizeof(DWORD))
                + GetLengthSid(trustee);
    }
    std::vector<DWORD> buffer((size + sizeof(DWORD) - 1) / sizeof(DWORD), 0);
    auto* acl = reinterpret_cast<PACL>(buffer.data());
    if(InitializeAcl(acl, static_cast<DWORD>(buffer.size() * sizeof(DWORD)), ACL_REVISION) == FALSE)
    {
        return {};
    }
    for(auto* trustee : trustees)
    {
        if(AddAccessAllowedAceEx(acl,
                                 ACL_REVISION,
                                 OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE,
                                 FILE_ALL_ACCESS,
                                 trustee)
           == FALSE)
        {
            return {};
        }
    }
    return buffer;
}

std::string asciiOf(const wchar_t* text)
{
    std::string narrow;
    for(; *text != L'\0'; ++text)
    {
        narrow.push_back(static_cast<char>(*text));
    }
    return narrow;
}

/// "S-1-5-21-..." for @p sid; empty on failure. SID strings are ASCII.
std::string sidString(PSID sid)
{
    LPWSTR raw = nullptr;
    if(ConvertSidToStringSidW(sid, &raw) == FALSE)
    {
        return {};
    }
    const LocalPtr<wchar_t> text(raw);
    return asciiOf(text.get());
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

DirectoryTrust checkDirectoryTrust(const std::filesystem::path& path, bool allowSymlink)
{
    if(!identity().valid())
    {
        return DirectoryTrust::FAILED;
    }
    DWORD error = ERROR_SUCCESS;
    const auto handle
        = openDirectory(leafOf(path), FILE_READ_ATTRIBUTES | READ_CONTROL, allowSymlink, error);
    if(!handle.valid())
    {
        return trustOfOpenError(error);
    }
    if(const auto problem = directoryProblem(handle.get(), allowSymlink))
    {
        return *problem;
    }
    const auto security
        = securityOf(handle.get(), OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION);
    if(!security)
    {
        return DirectoryTrust::FAILED;
    }
    if(!isTrustedOwner(security->owner))
    {
        return DirectoryTrust::FOREIGN;
    }
    return trustOfDacl(security->dacl);
}

bool makeDirectoryPrivate(const std::filesystem::path& path, bool allowSymlink)
{
    if(!identity().valid())
    {
        return false;
    }
    DWORD error = ERROR_SUCCESS;
    const auto handle = openDirectory(
        leafOf(path), FILE_READ_ATTRIBUTES | READ_CONTROL | WRITE_DAC, allowSymlink, error);
    if(!handle.valid() || directoryProblem(handle.get(), allowSymlink))
    {
        return false;
    }
    const auto security = securityOf(handle.get(), OWNER_SECURITY_INFORMATION);
    if(!security || !isTrustedOwner(security->owner))
    {
        return false;
    }
    auto acl = privateAcl();
    if(acl.empty())
    {
        return false;
    }
    // PROTECTED: the parent's inheritable ACEs no longer apply.
    return SetSecurityInfo(handle.get(),
                           SE_FILE_OBJECT,
                           DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                           nullptr,
                           nullptr,
                           reinterpret_cast<PACL>(acl.data()),
                           nullptr)
           == ERROR_SUCCESS;
}

DirectoryTrust ensurePrivateDirectory(const std::filesystem::path& path, bool allowSymlink)
{
    const auto leaf = leafOf(path);
    const auto parent = leaf.parent_path();
    if(!parent.empty())
    {
        // A failure here shows up as the leaf's trust below.
        std::error_code ignored;
        std::filesystem::create_directories(parent, ignored);
    }

    // Create the leaf with the private DACL from the start, so it is never open to others. If
    // the DACL cannot be built, nothing is created and the trust check reports the leaf.
    auto acl = privateAcl();
    if(!acl.empty())
    {
        SECURITY_DESCRIPTOR descriptor{};
        if(InitializeSecurityDescriptor(&descriptor, SECURITY_DESCRIPTOR_REVISION) != FALSE
           && SetSecurityDescriptorDacl(
                  &descriptor, TRUE, reinterpret_cast<PACL>(acl.data()), FALSE)
                  != FALSE
           && SetSecurityDescriptorControl(&descriptor, SE_DACL_PROTECTED, SE_DACL_PROTECTED)
                  != FALSE)
        {
            SECURITY_ATTRIBUTES attributes{};
            attributes.nLength = static_cast<DWORD>(sizeof(attributes));
            attributes.lpSecurityDescriptor = &descriptor;
            attributes.bInheritHandle = FALSE;
            // ERROR_ALREADY_EXISTS and every other failure are judged by the trust check.
            static_cast<void>(CreateDirectoryW(leaf.c_str(), &attributes));
        }
    }

    auto trust = checkDirectoryTrust(leaf, allowSymlink);
    if(trust == DirectoryTrust::LOOSE && makeDirectoryPrivate(leaf, allowSymlink))
    {
        trust = checkDirectoryTrust(leaf, allowSymlink);
    }
    return trust;
}

PlacementInputs placementInputsFromEnvironment(std::filesystem::path configuredRoot,
                                               bool explicitRoot)
{
    namespace utilities = hipdnn_data_sdk::utilities;

    PlacementInputs inputs;
    inputs.configuredRoot = std::move(configuredRoot);
    inputs.explicitRoot = explicitRoot;
    inputs.keepSharedL1 = detail::isTruthy(utilities::getSecureEnv("HIPDNN_CACHE_SHARED_L1"));

    // Read paths as UTF-16 and store them as UTF-8, which resolvePlacement() converts back.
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
    inputs.xdgRuntimeDir
        = std::filesystem::path(utilities::getSecureEnvW(L"XDG_RUNTIME_DIR")).u8string();
    inputs.secureExecution = utilities::isSecureExecution();
    return inputs;
}

namespace detail
{

std::filesystem::path relocatedDirectoryName()
{
    // TEMP can be shared between users, so the name is per user like Linux's hipdnn-<uid>.
    // Without a user SID the trust check fails every candidate anyway.
    auto& id = identity();
    const auto user = id.user.empty() ? std::string() : sidString(id.user.data());
    if(user.empty())
    {
        return "hipdnn";
    }
    return "hipdnn-" + hipdnn_data_sdk::utilities::sha256Hex(user).substr(0, 16);
}

std::string describeOwner(const std::filesystem::path& path)
{
    DWORD error = ERROR_SUCCESS;
    const auto handle = openDirectory(leafOf(path), READ_CONTROL, false, error);
    if(!handle.valid())
    {
        return {};
    }
    const auto security = securityOf(handle.get(), OWNER_SECURITY_INFORMATION);
    if(!security || security->owner == nullptr)
    {
        return {};
    }
    const auto owner = sidString(security->owner);
    return owner.empty() ? std::string() : "SID " + owner;
}

} // namespace detail

} // namespace hipdnn_backend::cache
