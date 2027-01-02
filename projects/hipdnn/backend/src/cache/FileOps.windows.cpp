// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/FileOps.hpp"

// Brings in <windows.h> under the NOMINMAX / WIN32_LEAN_AND_MEAN guard.
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <utility>

namespace hipdnn_backend::cache::file_ops
{

namespace
{

// FILE_INFO_BY_HANDLE_CLASS values and flags added in Windows 10 1607 (RS1), and the
// IGNORE_READONLY_ATTRIBUTE flags added in 1809 (RS5). Spelled out so the file builds with SDKs
// whose headers hide them behind _WIN32_WINNT; a system that does not know them rejects the
// call, and the callers fall back.
constexpr int FILE_RENAME_INFO_EX_CLASS = 22; // FileRenameInfoEx
constexpr int FILE_DISPOSITION_INFO_EX_CLASS = 21; // FileDispositionInfoEx
constexpr DWORD RENAME_FLAG_REPLACE_IF_EXISTS = 0x00000001; // FILE_RENAME_FLAG_REPLACE_IF_EXISTS
constexpr DWORD RENAME_FLAG_POSIX_SEMANTICS = 0x00000002; // FILE_RENAME_FLAG_POSIX_SEMANTICS
constexpr DWORD RENAME_FLAG_IGNORE_READONLY_ATTRIBUTE
    = 0x00000040; // FILE_RENAME_FLAG_IGNORE_READONLY_ATTRIBUTE
constexpr DWORD DISPOSITION_FLAG_DELETE = 0x00000001; // FILE_DISPOSITION_FLAG_DELETE
constexpr DWORD DISPOSITION_FLAG_POSIX_SEMANTICS
    = 0x00000002; // FILE_DISPOSITION_FLAG_POSIX_SEMANTICS
constexpr DWORD DISPOSITION_FLAG_IGNORE_READONLY_ATTRIBUTE
    = 0x00000010; // FILE_DISPOSITION_FLAG_IGNORE_READONLY_ATTRIBUTE

/// Layout of FILE_DISPOSITION_INFO_EX.
struct DispositionInfoEx
{
    DWORD flags;
};

/// Largest single ReadFile or WriteFile request.
constexpr DWORD MAX_IO_CHUNK = 1u << 30;

bool hasExtendedPrefix(const std::wstring& native) noexcept
{
    return native.size() >= 4
           && (native.compare(0, 4, L"\\\\?\\") == 0 || native.compare(0, 4, L"\\\\.\\") == 0);
}

/// What lastErrorCode() reports: the Win32 error behind the calling thread's most recent call.
thread_local uint32_t lastCallError = 0;

/// Starts a call that returns a FileError, forgetting the error of the one before.
void beginCall() noexcept
{
    lastCallError = 0;
}

/// Records @p error as the system error behind the failure being reported, and returns it.
DWORD noteError(DWORD error) noexcept
{
    lastCallError = static_cast<uint32_t>(error);
    return error;
}

FileError classifyError(DWORD error) noexcept;

} // namespace

std::wstring extendedPath(const std::filesystem::path& path)
{
    const std::wstring& raw = path.native();
    if(raw.empty() || hasExtendedPrefix(raw))
    {
        return raw;
    }
    const DWORD needed = ::GetFullPathNameW(raw.c_str(), 0, nullptr, nullptr);
    if(needed == 0)
    {
        return raw;
    }
    std::wstring full(needed, L'\0');
    const DWORD written = ::GetFullPathNameW(raw.c_str(), needed, full.data(), nullptr);
    if(written == 0 || written >= needed)
    {
        return raw;
    }
    full.resize(written);
    if(hasExtendedPrefix(full))
    {
        return full;
    }
    if(full.size() >= 2 && full[0] == L'\\' && full[1] == L'\\')
    {
        return L"\\\\?\\UNC\\" + full.substr(2);
    }
    return L"\\\\?\\" + full;
}

std::filesystem::path filesystemPath(const std::filesystem::path& path)
{
    return std::filesystem::path(extendedPath(path));
}

namespace
{
FileError classifyError(DWORD error) noexcept
{
    noteError(error);
    switch(error)
    {
    case ERROR_FILE_NOT_FOUND:
    case ERROR_PATH_NOT_FOUND:
    case ERROR_DELETE_PENDING:
    case ERROR_BAD_NETPATH:
    case ERROR_BAD_NET_NAME:
    case ERROR_DIRECTORY:
        return FileError::NOT_FOUND;
    case ERROR_FILE_EXISTS:
    case ERROR_ALREADY_EXISTS:
        return FileError::EXISTS;
    case ERROR_ACCESS_DENIED:
    case ERROR_WRITE_PROTECT:
        return FileError::READ_ONLY;
    case ERROR_DISK_FULL:
    case ERROR_HANDLE_DISK_FULL:
    case ERROR_DISK_QUOTA_EXCEEDED:
        return FileError::NO_SPACE;
    case ERROR_NOT_SUPPORTED:
    case ERROR_INVALID_FUNCTION:
        return FileError::NOT_SUPPORTED;
    case ERROR_SHARING_VIOLATION:
    case ERROR_LOCK_VIOLATION:
        return FileError::BUSY;
    default:
        return FileError::OTHER;
    }
}

FileError lastError() noexcept
{
    return classifyError(GetLastError());
}

/// Classifies a failed rename or link. Access denied there comes from the target, not from the
/// directory: a name pending deletion (STATUS_DELETE_PENDING), a destination a reader holds
/// open without delete sharing, or a directory in the way. None of those means the medium is
/// read-only, so only a creation failure in a directory latches the store read-only.
FileError classifyTargetError(DWORD error) noexcept
{
    noteError(error);
    if(error == ERROR_ACCESS_DENIED)
    {
        return FileError::BUSY;
    }
    return classifyError(error);
}

/// True if @p handle carries a name-surrogate reparse tag (symlink, NTFS junction, mount point)
/// or if its reparse tag cannot be inspected (fail closed). Non-surrogate filter tags such as
/// WCI, Data Deduplication, Cloud Files, and WOF return false.
bool isNameSurrogateHandle(HANDLE handle) noexcept
{
    FILE_ATTRIBUTE_TAG_INFO tagInfo{};
    if(!::GetFileInformationByHandleEx(handle, FileAttributeTagInfo, &tagInfo, sizeof(tagInfo)))
    {
        return true;
    }
    return IsReparseTagNameSurrogate(tagInfo.ReparseTag) != FALSE;
}

/// What a name looks like to a create that was denied access through it.
enum class NameState
{
    PRESENT, ///< Exists and is not pending deletion.
    MISSING, ///< Does not exist (any more).
    PENDING, ///< Pending deletion, or cannot even be opened to read its attributes.
};

/// A non-POSIX delete (std::filesystem::remove_all, Explorer, other tools) keeps a name until
/// its last handle closes, and every create or open through it fails with access denied
/// (STATUS_DELETE_PENDING). Opening such a name fails the same way, so a name that cannot be
/// opened even to read its attributes counts as pending.
NameState nameState(const std::filesystem::path& path) noexcept
{
    std::wstring target;
    try
    {
        target = extendedPath(path);
    }
    catch(...)
    {
        return NameState::PENDING;
    }
    HANDLE handle = CreateFileW(target.c_str(),
                                FILE_READ_ATTRIBUTES,
                                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                nullptr,
                                OPEN_EXISTING,
                                FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
                                nullptr);
    if(handle == INVALID_HANDLE_VALUE)
    {
        const DWORD error = GetLastError();
        return error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND ? NameState::MISSING
                                                                              : NameState::PENDING;
    }
    FILE_STANDARD_INFO info{};
    const bool pending
        = GetFileInformationByHandleEx(handle, FileStandardInfo, &info, sizeof(info)) != FALSE
          && info.DeletePending != FALSE;
    CloseHandle(handle);
    return pending ? NameState::PENDING : NameState::PRESENT;
}

/// Runs @p create, which makes @p target and returns ERROR_SUCCESS or a Win32 error, and
/// classifies a failure. Access denied is READ_ONLY only when it persists while @p target is
/// not pending deletion and its directory is present: a concurrent clear() deleting directories
/// makes creates through them fail the same way for a moment, and that must not latch the store
/// read-only (C6). Those transient cases are BUSY, a failed write.
template <typename Create>
FileError createClassified(const std::filesystem::path& target, Create create) noexcept
{
    constexpr int ATTEMPTS = 3;
    DWORD error = create();
    for(int attempt = 1; error == ERROR_ACCESS_DENIED; ++attempt)
    {
        noteError(error);
        if(nameState(target) == NameState::PENDING
           || nameState(target.parent_path()) != NameState::PRESENT)
        {
            return FileError::BUSY;
        }
        if(attempt == ATTEMPTS)
        {
            return FileError::READ_ONLY;
        }
        // The directory may have been deleted and created again since the first try.
        error = create();
    }
    return error == ERROR_SUCCESS ? FileError::OK : classifyError(error);
}

/// Classifies a failed delete of @p file. Access denied on a name that is pending deletion, or
/// whose directory is gone, means another deleter got there first (a concurrent clear()), so the
/// entry counts as gone. On the DeleteFileW fallback a read-only attribute also denies access;
/// that is a failed delete, not a read-only medium. Only a denial on a present, ordinary file
/// latches the store read-only (C6).
FileError classifyDeleteError(const std::filesystem::path& file, DWORD error) noexcept
{
    noteError(error);
    if(error != ERROR_ACCESS_DENIED)
    {
        return classifyError(error);
    }
    if(nameState(file) != NameState::PRESENT || nameState(file.parent_path()) != NameState::PRESENT)
    {
        return FileError::NOT_FOUND;
    }
    std::wstring target;
    try
    {
        target = extendedPath(file);
    }
    catch(...)
    {
        return FileError::OTHER;
    }
    const DWORD attributes = GetFileAttributesW(target.c_str());
    if(attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_READONLY) != 0)
    {
        return FileError::BUSY;
    }
    return FileError::READ_ONLY;
}

/// True if SetFileInformationByHandle rejected the information class itself, which older
/// Windows versions and some file systems (FAT, exFAT, some SMB servers) do.
bool isUnsupportedInfoClass(DWORD error) noexcept
{
    return error == ERROR_INVALID_PARAMETER || error == ERROR_NOT_SUPPORTED
           || error == ERROR_INVALID_FUNCTION;
}

/// True for the rename errors that clear by themselves, so replaceFile() retries them:
/// - A sharing violation or access denied, while another process has one of the files open
///   without delete sharing (antivirus scanners and indexers do for a moment after a file is
///   written) or the destination waits, pending deletion, for its last handle to close. Git for
///   Windows retries the same two errors (is_file_in_use_error() in compat/mingw.c).
/// - Path not found. On the Windows Server 2025 CI runners, a rename that replaces a file
///   written moments before fails that way now and then, while both files exist and no process
///   has them open, and succeeds when retried a few milliseconds later.
/// Access denied and path not found can also last (a directory in the way, or one a concurrent
/// clear() removed); that costs one retry window.
bool isTransientReplaceError(DWORD error) noexcept
{
    return error == ERROR_SHARING_VIOLATION || error == ERROR_ACCESS_DENIED
           || error == ERROR_PATH_NOT_FOUND;
}

/// The sleeps, in milliseconds, before each retry of a replace that failed with one of those
/// errors. Sleep(0) first gives up the time slice so another process can finish. The five
/// retries ask for 71 ms of sleep in all; with the default 15.6 ms timer tick that is roughly 50
/// to 110 ms. A condition that lasts longer is a failed write, never a hang. Git for Windows
/// retries renames on the same schedule, and its POSIX-semantics rename does so because "other
/// applications may not set FILE_SHARE_DELETE":
/// https://github.com/git/git/blob/2b8f67cf026274450a444a363100d33b45040298/compat/mingw.c#L243
/// https://github.com/git/git/blob/2b8f67cf026274450a444a363100d33b45040298/compat/mingw.c#L2608
constexpr std::array<DWORD, 5> REPLACE_RETRY_DELAYS_MS{0, 1, 10, 20, 40};

HANDLE openForDelete(const std::filesystem::path& file) noexcept
{
    std::wstring target;
    try
    {
        target = extendedPath(file);
    }
    catch(...)
    {
        ::SetLastError(ERROR_OUTOFMEMORY);
        return INVALID_HANDLE_VALUE;
    }
    return CreateFileW(target.c_str(),
                       DELETE | SYNCHRONIZE,
                       FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                       nullptr,
                       OPEN_EXISTING,
                       FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT,
                       nullptr);
}

/// The POSIX-semantics replacing rename: succeeds while readers hold @p to open with delete
/// sharing. Returns the Win32 error, or ERROR_SUCCESS.
DWORD posixRename(const std::filesystem::path& from, const std::filesystem::path& to)
{
    const std::wstring name = extendedPath(to);
    if(name.empty())
    {
        return ERROR_INVALID_NAME;
    }
    const size_t nameBytes = name.size() * sizeof(wchar_t);
    const size_t nameOffset = offsetof(FILE_RENAME_INFO, FileName);
    const size_t totalBytes = nameOffset + nameBytes + sizeof(wchar_t);
    if(nameBytes > MAXDWORD || totalBytes > MAXDWORD)
    {
        return ERROR_FILENAME_EXCED_RANGE;
    }

    // A vector of the struct itself keeps the buffer aligned for FILE_RENAME_INFO.
    std::vector<FILE_RENAME_INFO> buffer((totalBytes + sizeof(FILE_RENAME_INFO) - 1)
                                         / sizeof(FILE_RENAME_INFO));
    auto* info = buffer.data();
    // The first member is a union of BOOLEAN ReplaceIfExists and DWORD Flags in SDKs that know
    // FileRenameInfoEx; older SDKs declare only the BOOLEAN, followed by padding up to the
    // HANDLE alignment, so the DWORD fits either way.
    const DWORD flags = RENAME_FLAG_REPLACE_IF_EXISTS | RENAME_FLAG_POSIX_SEMANTICS
                        | RENAME_FLAG_IGNORE_READONLY_ATTRIBUTE;
    std::memcpy(info, &flags, sizeof(flags));
    info->RootDirectory = nullptr;
    info->FileNameLength = static_cast<DWORD>(nameBytes);
    std::memcpy(reinterpret_cast<unsigned char*>(info) + nameOffset, name.c_str(), nameBytes);

    HANDLE handle = openForDelete(from);
    if(handle == INVALID_HANDLE_VALUE)
    {
        return GetLastError();
    }
    const BOOL renamed = SetFileInformationByHandle(
        handle,
        static_cast<FILE_INFO_BY_HANDLE_CLASS>(FILE_RENAME_INFO_EX_CLASS),
        info,
        static_cast<DWORD>(totalBytes));
    const DWORD error = renamed ? ERROR_SUCCESS : GetLastError();
    CloseHandle(handle);
    return error;
}

/// The classic replacing move, where the POSIX-semantics rename is not supported. It fails with
/// a sharing violation or access denied while any other handle holds @p to open, even one with
/// delete sharing. Returns the Win32 error, or ERROR_SUCCESS.
DWORD moveReplacing(const std::filesystem::path& from, const std::filesystem::path& to)
{
    const auto fromPath = extendedPath(from);
    const auto toPath = extendedPath(to);
    if(MoveFileExW(
           fromPath.c_str(), toPath.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
    {
        return ERROR_SUCCESS;
    }
    return GetLastError();
}

} // namespace

void FileHandle::close() noexcept
{
    if(valid())
    {
        CloseHandle(_handle);
        _handle = invalidNativeFileHandle();
    }
}

FileError makeDirectory(const std::filesystem::path& directory) noexcept
{
    beginCall();
    // The directory inherits the parent's ACL. The cache root is a per-user directory (the
    // placement component sets its access), so its subdirectories are private as well.
    return createClassified(directory, [&directory]() -> DWORD {
        const auto target = extendedPath(directory);
        if(CreateDirectoryW(target.c_str(), nullptr))
        {
            return ERROR_SUCCESS;
        }
        const DWORD error = GetLastError();
        return error == ERROR_ALREADY_EXISTS ? ERROR_SUCCESS : error;
    });
}

FileError createExclusive(const std::filesystem::path& file, FileHandle& out) noexcept
{
    beginCall();
    return createClassified(file, [&file, &out]() -> DWORD {
        const auto target = extendedPath(file);
        HANDLE handle = CreateFileW(
            target.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if(handle == INVALID_HANDLE_VALUE)
        {
            return GetLastError();
        }
        out = FileHandle(handle);
        return ERROR_SUCCESS;
    });
}

FileError writeAll(const FileHandle& file,
                   hipdnn_data_sdk::utilities::cache::ConstBytes bytes) noexcept
{
    beginCall();
    size_t written = 0;
    while(written < bytes.size)
    {
        const auto chunk = static_cast<DWORD>(
            std::min<size_t>(bytes.size - written, static_cast<size_t>(MAX_IO_CHUNK)));
        DWORD done = 0;
        if(!WriteFile(file.get(), bytes.data + written, chunk, &done, nullptr))
        {
            return lastError();
        }
        if(done == 0)
        {
            return FileError::OTHER;
        }
        written += done;
    }
    return FileError::OK;
}

FileError syncToStorage(const FileHandle& file) noexcept
{
    beginCall();
    return FlushFileBuffers(file.get()) ? FileError::OK : lastError();
}

bool isReparseOrSymlink(const std::filesystem::path& path) noexcept
{
    std::wstring target;
    try
    {
        target = extendedPath(path);
    }
    catch(...)
    {
        return false;
    }
    const DWORD attrs = ::GetFileAttributesW(target.c_str());
    if(attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT) == 0)
    {
        return false;
    }
    HANDLE handle = ::CreateFileW(target.c_str(),
                                  FILE_READ_ATTRIBUTES,
                                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                  nullptr,
                                  OPEN_EXISTING,
                                  FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
                                  nullptr);
    if(handle == INVALID_HANDLE_VALUE)
    {
        return true;
    }
    const bool surrogate = isNameSurrogateHandle(handle);
    ::CloseHandle(handle);
    return surrogate;
}

FileError openForRead(const std::filesystem::path& file, FileHandle& out) noexcept
{
    beginCall();
    std::wstring target;
    try
    {
        target = extendedPath(file);
    }
    catch(...)
    {
        return FileError::OTHER;
    }
    HANDLE handle = CreateFileW(target.c_str(),
                                GENERIC_READ,
                                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                nullptr,
                                OPEN_EXISTING,
                                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN
                                    | FILE_FLAG_OPEN_REPARSE_POINT,
                                nullptr);
    if(handle == INVALID_HANDLE_VALUE)
    {
        return lastError();
    }
    FileHandle owned(handle);
    if(GetFileType(handle) != FILE_TYPE_DISK)
    {
        return FileError::OTHER;
    }
    BY_HANDLE_FILE_INFORMATION info{};
    if(!GetFileInformationByHandle(handle, &info)
       || (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0)
    {
        return FileError::OTHER;
    }
    if((info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0)
    {
        if(isNameSurrogateHandle(handle))
        {
            return FileError::OTHER;
        }
        // Non-surrogate filter reparse point (dedup.sys, cldflt.sys, wcifs.sys, wof.sys):
        // re-open without FILE_FLAG_OPEN_REPARSE_POINT so the filter driver hydrates content.
        owned.close();
        HANDLE reopened = CreateFileW(target.c_str(),
                                      GENERIC_READ,
                                      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                      nullptr,
                                      OPEN_EXISTING,
                                      FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
                                      nullptr);
        if(reopened == INVALID_HANDLE_VALUE)
        {
            return lastError();
        }
        owned = FileHandle(reopened);
        BY_HANDLE_FILE_INFORMATION reopenedInfo{};
        if(GetFileType(reopened) != FILE_TYPE_DISK
           || !GetFileInformationByHandle(reopened, &reopenedInfo)
           || (reopenedInfo.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0
           || ((reopenedInfo.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0
               && isNameSurrogateHandle(reopened)))
        {
            return FileError::OTHER;
        }
    }
    out = std::move(owned);
    return FileError::OK;
}

FileError readAll(const FileHandle& file, uint64_t maxBytes, std::vector<uint8_t>& out) noexcept
{
    beginCall();
    out.clear();
    LARGE_INTEGER size{};
    if(!GetFileSizeEx(file.get(), &size))
    {
        return lastError();
    }
    if(size.QuadPart < 0)
    {
        return FileError::OTHER;
    }
    const auto expected = static_cast<uint64_t>(size.QuadPart);
    if(expected > maxBytes)
    {
        return FileError::TOO_LARGE;
    }
    try
    {
        // One byte more than the size, so the end of file is seen without a second resize when
        // the size is right. The loop still reads to the end: the size is only a hint.
        out.resize(static_cast<size_t>(expected) + 1);
        size_t total = 0;
        while(true)
        {
            if(total == out.size())
            {
                if(total > maxBytes)
                {
                    out.clear();
                    return FileError::TOO_LARGE;
                }
                out.resize(total + 65536);
            }
            const auto chunk = static_cast<DWORD>(
                std::min<size_t>(out.size() - total, static_cast<size_t>(MAX_IO_CHUNK)));
            DWORD done = 0;
            if(!ReadFile(file.get(), out.data() + total, chunk, &done, nullptr))
            {
                const auto error = lastError();
                out.clear();
                return error;
            }
            if(done == 0)
            {
                break;
            }
            total += done;
        }
        if(total > maxBytes)
        {
            out.clear();
            return FileError::TOO_LARGE;
        }
        out.resize(total);
    }
    catch(...)
    {
        out.clear();
        return FileError::OTHER;
    }
    return FileError::OK;
}

FileError replaceFile(const std::filesystem::path& from, const std::filesystem::path& to) noexcept
{
    beginCall();
    auto usePosixRename = true;
    size_t retries = 0;
    while(true)
    {
        DWORD error = ERROR_SUCCESS;
        try
        {
            error = usePosixRename ? posixRename(from, to) : moveReplacing(from, to);
        }
        catch(...)
        {
            return FileError::OTHER;
        }
        if(error == ERROR_SUCCESS)
        {
            return FileError::OK;
        }
        if(usePosixRename && isUnsupportedInfoClass(error))
        {
            // Older Windows, FAT and exFAT, some SMB servers.
            usePosixRename = false;
            continue;
        }
        if(!isTransientReplaceError(error) || retries == REPLACE_RETRY_DELAYS_MS.size())
        {
            return classifyTargetError(error);
        }
        Sleep(REPLACE_RETRY_DELAYS_MS[retries]);
        ++retries;
    }
}

FileError linkFile(const std::filesystem::path& existing,
                   const std::filesystem::path& newName) noexcept
{
    beginCall();
    std::wstring existingPath;
    std::wstring newPath;
    try
    {
        existingPath = extendedPath(existing);
        newPath = extendedPath(newName);
    }
    catch(...)
    {
        return FileError::OTHER;
    }
    if(CreateHardLinkW(newPath.c_str(), existingPath.c_str(), nullptr))
    {
        return FileError::OK;
    }
    const DWORD error = noteError(GetLastError());
    switch(error)
    {
    case ERROR_ALREADY_EXISTS:
    case ERROR_FILE_EXISTS:
        return FileError::EXISTS;
    case ERROR_NOT_SUPPORTED:
    case ERROR_INVALID_FUNCTION:
    case ERROR_NOT_SAME_DEVICE:
        return FileError::NOT_SUPPORTED;
    default:
        return classifyTargetError(error);
    }
}

FileError removeFile(const std::filesystem::path& file) noexcept
{
    beginCall();
    // POSIX-semantics delete removes the name at once even while readers hold the file open, so
    // a later put can create the name again, and it ignores a read-only attribute as unlink does.
    // Fall back to DeleteFileW where it is not supported.
    HANDLE handle = openForDelete(file);
    if(handle == INVALID_HANDLE_VALUE)
    {
        return classifyDeleteError(file, GetLastError());
    }
    DispositionInfoEx info{DISPOSITION_FLAG_DELETE | DISPOSITION_FLAG_POSIX_SEMANTICS
                           | DISPOSITION_FLAG_IGNORE_READONLY_ATTRIBUTE};
    const BOOL deleted = SetFileInformationByHandle(
        handle,
        static_cast<FILE_INFO_BY_HANDLE_CLASS>(FILE_DISPOSITION_INFO_EX_CLASS),
        &info,
        static_cast<DWORD>(sizeof(info)));
    const DWORD error = deleted ? ERROR_SUCCESS : GetLastError();
    CloseHandle(handle);
    if(error == ERROR_SUCCESS)
    {
        return FileError::OK;
    }
    if(!isUnsupportedInfoClass(error))
    {
        return classifyDeleteError(file, error);
    }
    std::wstring target;
    try
    {
        target = extendedPath(file);
    }
    catch(...)
    {
        return FileError::OTHER;
    }
    return DeleteFileW(target.c_str()) ? FileError::OK : classifyDeleteError(file, GetLastError());
}

FileError openLockFile(const std::filesystem::path& file, FileHandle& out) noexcept
{
    beginCall();
    return createClassified(file, [&file, &out]() -> DWORD {
        const auto target = extendedPath(file);
        HANDLE handle = CreateFileW(target.c_str(),
                                    GENERIC_READ | GENERIC_WRITE,
                                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                    nullptr,
                                    OPEN_ALWAYS,
                                    FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT,
                                    nullptr);
        if(handle == INVALID_HANDLE_VALUE)
        {
            return GetLastError();
        }
        FileHandle owned(handle);
        BY_HANDLE_FILE_INFORMATION info{};
        if(!GetFileInformationByHandle(handle, &info))
        {
            return GetLastError();
        }
        if((info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0
           && isNameSurrogateHandle(handle))
        {
            return ERROR_CANT_ACCESS_FILE;
        }
        out = std::move(owned);
        return ERROR_SUCCESS;
    });
}

FileError tryLockExclusive(const FileHandle& file) noexcept
{
    beginCall();
    OVERLAPPED overlapped{};
    if(LockFileEx(file.get(),
                  LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
                  0,
                  MAXDWORD,
                  MAXDWORD,
                  &overlapped))
    {
        return FileError::OK;
    }
    const DWORD error = noteError(GetLastError());
    if(error == ERROR_LOCK_VIOLATION || error == ERROR_IO_PENDING)
    {
        return FileError::BUSY;
    }
    return classifyError(error);
}

void unlockFile(const FileHandle& file) noexcept
{
    OVERLAPPED overlapped{};
    UnlockFileEx(file.get(), 0, MAXDWORD, MAXDWORD, &overlapped);
}

uint32_t lastErrorCode() noexcept
{
    return lastCallError;
}

std::string hostName()
{
    std::array<wchar_t, MAX_COMPUTERNAME_LENGTH + 1> buffer{};
    auto length = static_cast<DWORD>(buffer.size());
    std::string name;
    if(GetComputerNameW(buffer.data(), &length))
    {
        for(DWORD i = 0; i < length && i < buffer.size() && name.size() < 32; ++i)
        {
            const wchar_t c = buffer[i];
            const bool keep = (c >= L'a' && c <= L'z') || (c >= L'A' && c <= L'Z')
                              || (c >= L'0' && c <= L'9') || c == L'-';
            name.push_back(keep ? static_cast<char>(c) : '-');
        }
    }
    return name.empty() ? std::string("host") : name;
}

uint64_t processId() noexcept
{
    return static_cast<uint64_t>(GetCurrentProcessId());
}

} // namespace hipdnn_backend::cache::file_ops
